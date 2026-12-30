"""Gen attention for long calls whose tokens are split over the ranks: ``gen_attn_sampled_nki.gen_attn`` (read it first: method,
overflow statistic, layouts) for the queries of one rank against the keys of all.

``gen_attn(qT, kT, v, kbias, qbias, cosT, sinT, qn)`` -> (oT, den). qT [nq hd, n]: this rank's n queries, all heads, as the projection
gives them: QK norm (weight qn [hd]) and RoPE (cosT, sinT [hd, n]) run in here, behind the matmuls; kT [nkv hd, M] (normed and rotated), v [M, nkv hd],
kbias [M, 1]: prompt keys, then the N = RANKS * n generated ones; qbias [n, 1]: 0 for a real query, MASKED for padding.
oT [nq hd, n]; den [nkv, blocks of the KV head]. n is a multiple of 4 (2340 for 9360 tokens), M of 128; the M - N prompt keys take what
is left, so the first generated keys can share a 128-key tile with the last prompt keys.

A program handles several KV heads in one pipeline: the next head's K and V are loaded behind the matmuls of the current one
(two buffers of 2 x 2 M bytes per partition, 77 KB at M = 9600).

QK norm and RoPE of a block (as in plan 6's kernel): the squares and the rsqrt on ScalarE, their sum over the dims and rotate_half as one
matmul each (a signed permutation, exact), four VectorE passes. ``model/core.py`` rounds to bf16 after each step; here y = x *
rsqrt(mean(x^2) + EPS) * w is rounded once and y * cos + rotate_half(y) * sin once. The steps of the next query block are spread over
the first key tiles of the current one.
"""

import math

import nki.isa as nisa
import nki.language as nl

P = 128
HD = 128
QT = 512  # moving free dimension limit on trn2
MASKED = -1.0e30


def gen_attn(qT, kT, v, kbias, qbias, cosT, sinT, qn):
    EPS = 1.0e-6  # Cosmos3Config.rms_norm_eps; engine.py checks it
    GAP = 2  # key tiles between two steps of the next block's QK norm + RoPE
    RANKS = 4
    MARGIN = 65.0  # exponent units above the sampled maximum

    def _transpose(dst, src, eye):
        """dst [128, 128] (PSUM) = src^T, bit exact."""
        nisa.nc_matmul(dst=dst, stationary=src, moving=eye, is_transpose=True, accumulate=False)

    def _norm_rope(dst, x, n, w, a):
        """The steps, to be called in order, of dst = RoPE(RMSNorm(x) * w), [128, n], for the generated tokens a .. a + n."""
        t = {}

        def tile(name, dtype, buffer):
            t[name] = nl.ndarray((P, QT), dtype=dtype, buffer=buffer)
            return t[name][:, 0:n]

        def square():
            nisa.activation(dst=tile("sq", bf16, nl.sbuf), op=nl.square, data=x[:, 0:n])

        def total():
            nisa.nc_matmul(dst=tile("sum", f32, nl.psum), stationary=ones, moving=t["sq"][:, 0:n], accumulate=False)

        def rsqrt():
            nisa.activation(dst=tile("r", f32, nl.sbuf), op=nl.rsqrt, data=t["sum"][:, 0:n], scale=1.0 / HD, bias=eps)

        def scale():
            nisa.scalar_tensor_tensor(dst=tile("y", bf16, nl.sbuf), data=x[:, 0:n], op0=nl.multiply, operand0=w,
                                      op1=nl.multiply, operand1=t["r"][:, 0:n])

        def rotate():
            nisa.nc_matmul(dst=tile("rot", f32, nl.psum), stationary=half, moving=t["y"][:, 0:n], accumulate=False)
            nisa.tensor_tensor(dst=tile("c", f32, nl.sbuf), data1=t["y"][:, 0:n], data2=cos[:, a:a + n], op=nl.multiply)

        def sine():
            nisa.tensor_tensor(dst=tile("s", f32, nl.sbuf), data1=t["rot"][:, 0:n], data2=sin[:, a:a + n], op=nl.multiply)

        def add():
            nisa.tensor_tensor(dst=dst[:, 0:n], data1=t["c"][:, 0:n], data2=t["s"][:, 0:n], op=nl.add)

        return [square, total, rsqrt, scale, rotate, sine, add]

    # A block is one head and up to 512 queries: (h, q0, qn, qh, K, V). qh is ready
    # once the returned steps have run.
    def _load(h, q0):
        m = min(QT, n - q0)
        kh, vh = bufs[h // g // nprog % 2]
        raw, qh = (nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf) for _ in range(2))
        nisa.dma_copy(dst=raw[:, 0:m], src=qT[h * HD:(h + 1) * HD, q0:q0 + m])
        return (h, q0, m, qh, kh, vh), _norm_rope(qh, raw, m, wq, q0)

    def _coarse(block, i):
        """Scores of the i-th 128-key block of the sample: all prompt keys, then every STRIDE-th generated key."""
        qn, qh, kh = block[2], block[3], block[4]
        s = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)
        a = starts[i]
        k = kh[:, a:a + P] if a < ub else kh[:, a:a + P * STRIDE:STRIDE]
        nisa.nc_matmul(dst=s[:, 0:qn], stationary=k, moving=qh[:, 0:qn], accumulate=False)
        return s

    def _score(block, j):
        """S^T = K_j Q^T, unscaled, in a new PSUM tile."""
        _, _, qn, qh, kh, _ = block
        s = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=s[:, 0:qn], stationary=kh[:, j * P:(j + 1) * P], moving=qh[:, 0:qn], accumulate=False)
        return s

    def _max_step(block, j, s, top):
        """Key block j of the sample: top = max(top, S + mask)."""
        qn = block[2]
        if j == 0:
            nisa.tensor_scalar(dst=top[:, 0:qn], data=s[:, 0:qn], op0=nl.add, operand0=cbias[:, j:j + 1])
        else:
            nisa.scalar_tensor_tensor(dst=top[:, 0:qn], data=s[:, 0:qn], op0=nl.add, operand0=cbias[:, j:j + 1],
                                      op1=nl.maximum, operand1=top[:, 0:qn])

    def _max_finish(block, top):
        """-(max + MARGIN) of q . k (unscaled) per query, the same value on every partition: [128, qn] fp32. The maximum is
        rounded to bf16 for the transposes; the same value scales every key of the query, so the softmax is unchanged."""
        qn = block[2]
        out = nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf)
        tb = nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tb[:, 0:qn], src=top[:, 0:qn])
        if qn % P:  # the transposes take whole 128 x 128 tiles
            nisa.memset(dst=tb[:, qn:qn + P - qn % P], value=0.0)
        for c in range(0, qn, P):
            t = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
            _transpose(t, tb[:, c:c + P], eye)
            col = nl.ndarray((P, 1), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=col, op=nl.maximum, data=t, axis=1)
            wide = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=wide, src=col.ap(pattern=[[1, P], [0, P]]))
            back = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
            _transpose(back, wide, eye)
            nisa.tensor_scalar(dst=out[:, c:c + P], data=back, op0=nl.multiply, operand0=-1.0,
                               op1=nl.add, operand1=-MARGIN * math.sqrt(HD))
        return out

    def _soft_step(block, j, s, shift, acc, den):
        """Key tile j: E = exp(S + shift); acc += V_j^T E; den += ones^T E."""
        qn, vh = block[2], block[5]
        x = nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=x[:, 0:qn], data1=s[:, 0:qn], data2=shift[:, 0:qn], op=nl.add)
        e = nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=e[:, 0:qn], op=nl.exp, data=x[:, 0:qn], scale=inv_sqrt, bias=bias[:, j:j + 1])
        nisa.nc_matmul(dst=acc[:, 0:qn], stationary=vh[:, j, :], moving=e[:, 0:qn], accumulate=(j > 0))
        nisa.nc_matmul(dst=den[:, 0:qn], stationary=ones, moving=e[:, 0:qn], accumulate=(j > 0))

    def _soft_finish(block, acc, den, dmax):
        """o^T = acc / den to HBM; dmax [1, 1] = the largest row sum of the block's real queries."""
        h, q0, qn = block[:3]
        real = nl.ndarray((1, QT), dtype=f32, buffer=nl.sbuf)  # kbias of the queries: 0, or MASKED for padding
        nisa.dma_copy(dst=real[:, 0:qn], src=qbias.ap(pattern=[[1, 1], [1, qn]], offset=q0))
        # min(den, 3e38 for a real query, 0 for a padded one); one partition is enough, all hold the same row sums
        nisa.tensor_scalar(dst=real[:, 0:qn], data=real[:, 0:qn], op0=nl.multiply, operand0=-3.0e38 / MASKED,
                           op1=nl.add, operand1=3.0e38)
        nisa.tensor_tensor(dst=real[:, 0:qn], data1=den[0:1, 0:qn], data2=real[:, 0:qn], op=nl.minimum)
        nisa.tensor_reduce(dst=dmax, op=nl.maximum, data=real[:, 0:qn], axis=1)
        rc = nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rc[:, 0:qn], data=den[:, 0:qn])
        out = nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=out[:, 0:qn], data1=acc[:, 0:qn], data2=rc[:, 0:qn], op=nl.multiply)
        nisa.dma_copy(dst=oT[h * HD:(h + 1) * HD, q0:q0 + qn], src=out[:, 0:qn])

    def _load_kv(kv):
        kh, vh = bufs[kv // nprog % 2]
        nisa.dma_copy(dst=kh, src=kT[kv * HD:(kv + 1) * HD, 0:M])
        nisa.dma_copy(dst=vh, src=v.ap(pattern=[[nkv * HD, P], [P * nkv * HD, nk], [1, HD]], offset=kv * HD))

    def _pipeline(kvs):
        """All blocks (h, q0) of the KV heads ``kvs``. One loop over the keys runs the softmax of a block and samples the
        next one. The other buffer takes the next KV head once the last block of the previous one is done."""
        blocks = [(h, q0) for kv in kvs for h in range(kv * g, (kv + 1) * g) for q0 in range(0, n, QT)]
        dmax = None
        _load_kv(kvs[0])
        nxt, steps = _load(*blocks[0])
        for step in steps:
            step()
        top = nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf)
        for i in range(nc):
            _max_step(nxt, i, _coarse(nxt, i), top)
        for i in range(len(blocks)):
            if i % nb == 0:
                dmax = nl.ndarray((1, nb), dtype=f32, buffer=nl.sbuf)
                if i // nb + 1 < len(kvs):
                    _load_kv(kvs[i // nb + 1])
            cur, shift = nxt, _max_finish(nxt, top)
            nxt, steps = _load(*blocks[i + 1]) if i + 1 < len(blocks) else (None, [])
            top = nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf)
            acc = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)  # o^T (unnormalised) [d, q]
            den = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)  # row sums, the same on every partition
            for j in range(nk):
                s = _score(cur, j)
                for i_step in range(len(steps)):
                    if j == (i_step * GAP if spread else 0):
                        steps[i_step]()
                c = j - lead
                if nxt is not None and c >= 0 and c % every == 0 and c // every < nc:
                    _max_step(nxt, c // every, _coarse(nxt, c // every), top)
                _soft_step(cur, j, s, shift, acc, den)
            _soft_finish(cur, acc, den, dmax[:, i % nb:i % nb + 1])
            if i % nb == nb - 1:
                kv = kvs[i // nb]
                nisa.dma_copy(dst=den_max[kv:kv + 1, :], src=dmax)

    f32, bf16 = nl.float32, nl.bfloat16
    n, M = qT.shape[1], kT.shape[1]
    N = RANKS * n
    nq, nkv = qT.shape[0] // HD, kT.shape[0] // HD
    g = nq // nkv
    assert n % 4 == 0 and M % P == 0 and M > N and nq % nkv == 0 and tuple(v.shape) == (M, nkv * HD), (qT.shape, kT.shape)
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    nk = M // P
    STRIDE = min(32, N // P)
    inv_sqrt = 1.0 / math.sqrt(HD)

    oT = nl.ndarray((nq * HD, n), dtype=bf16, buffer=nl.shared_hbm)
    nb = g * -(-n // QT)  # blocks per KV head
    den_max = nl.ndarray((nkv, nb), dtype=f32, buffer=nl.shared_hbm)
    ones = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    eye = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.affine_select(dst=eye, pattern=[[-1, P]], channel_multiplier=1, on_true_tile=ones, on_false_value=0.0,
                       cmp_op=nl.equal, offset=0)
    # half[k, m]: rotate_half(y) = half^T @ y, -y[m + 64] for m < 64, else y[m - 64]
    up, down, half = (nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf) for _ in range(3))
    for t, off in ((up, HD // 2), (down, -HD // 2)):  # 1 at column p + off
        nisa.affine_select(dst=t, pattern=[[-1, P]], channel_multiplier=1, on_true_tile=ones, on_false_value=0.0,
                           cmp_op=nl.equal, offset=off)
    nisa.tensor_tensor(dst=half, data1=up, data2=down, op=nl.subtract)
    eps = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=eps, value=EPS)
    wq = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    b = nl.ndarray((P, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=b, src=qn.ap(pattern=[[1, P], [1, 1]], offset=0))
    nisa.tensor_copy(dst=wq, src=b)
    cos, sin = (nl.ndarray((P, n), dtype=bf16, buffer=nl.sbuf) for _ in range(2))
    nisa.dma_copy(dst=cos, src=cosT)
    nisa.dma_copy(dst=sin, src=sinT)
    bias = nl.ndarray((P, nk), dtype=f32, buffer=nl.sbuf)  # bias[p, j] of key j * 128 + p
    nisa.dma_copy(dst=bias, src=kbias.ap(pattern=[[1, P], [P, nk]], offset=0))
    ub = M - N
    # first key of each 128-key block of the sample; the last prompt block may run into the generated keys, and the last
    # generated window may overlap the one before it
    starts = list(range(0, ub, P)) + [ub + min(a, N - P * STRIDE) for a in range(0, N, P * STRIDE)]
    nc = len(starts)
    spread = nk >= 7 * GAP + nc  # else (few keys) the next block's 7 preparation steps all run at the first key tile
    lead = 7 * GAP if spread else 0
    every = (nk - lead) // nc  # then one key block of its sample per that many key tiles of the main loop
    cbias = nl.ndarray((P, nc), dtype=f32, buffer=nl.sbuf)
    for i, a in enumerate(starts):
        nisa.dma_copy(dst=cbias[:, i:i + 1], src=kbias.ap(pattern=[[1 if a < ub else STRIDE, P], [1, 1]], offset=a))
    bufs = [(nl.ndarray((P, M), dtype=bf16, buffer=nl.sbuf), nl.ndarray((P, nk, HD), dtype=bf16, buffer=nl.sbuf)) for _ in range(2)]
    _pipeline([kv for kv in range(nkv) if kv % nprog == pid])
    return oT, den_max
