"""``gen_attn_own_nki.gen_attn`` (read it first) with two matmuls per key tile, not three: K_j Q^T and V_j^T E, 512 moving columns each.

The third one there, ones^T E for the row sums, goes to VectorE for most key tiles: tot += E, and a matmul at the end of the block sums tot over
the partitions. Every R-th group of W key tiles keeps the matmul, which balances the two engines (R = 0: none does).

VectorE has room for that because the softmax shift is one per block of up to 512 queries, not one per query: a constant, so it goes into the
exp's bias and no add per key tile is needed. Every query is divided by its own row sum, so a common shift cancels. It is that of the query
with the smallest sampled maximum: that one keeps its e^-65, the others sit higher by the spread of the maxima inside the block, which is
taken from the room below the alarm (``den``). One exp and one add serve W = 2 key tiles, which saves their fixed cost per instruction; the exp's
bias is one value per partition, so only tiles without a masked key are paired. BF16 E and V, FP32 sums, as there. Same arguments, same outputs.

W and R are measured: ms per launch of a whole 480p x 93 layer in a row, where the chip's power limit acts: gen_attn_own2_nki 11.14; W 1, R 4: 10.53
and 10.84; W 2, R 4: 10.79 and 11.05; W 2, R 8: 10.65 and 10.70; W 2, R 0: 11.11.

Above 12288 keys (480p x 189 frames) R is 0, and VectorE adds up to 4 groups in BF16 and then once in FP32: fewer bytes and shorter adds, which leaves it
time for all row sums. A partial sum that overflows is inf in BF16 as in FP32, so ``den`` still shows it. Measured at 4680 queries x 18816 keys, the kernel
alone in a row, against R 8 with FP32 adds right before and after: 18.72 for 19.81 and 19.88 ms, 19.74 for 20.04 and 22.02 (the power limit was falling
there); power times time 6% lower both times.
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
    W = 2  # key tiles per exp and per row sum: 1 or 2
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
        kh, vh = bufs[h // g // nprog % len(bufs)]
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

    def _score(block, js):
        """S^T = K_j Q^T, unscaled, of the key tiles js in a new PSUM tile [128, len(js), 512]."""
        _, _, qn, qh, kh, _ = block
        s = nl.ndarray((P, len(js), QT), dtype=f32, buffer=nl.psum)
        for i, j in enumerate(js):
            nisa.nc_matmul(dst=s[:, i, 0:qn], stationary=kh[:, j * P:(j + 1) * P], moving=qh[:, 0:qn], accumulate=False)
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
        """The exp's bias of every key for this block, [128, nk] fp32: the key's mask - (m + MARGIN), m the smallest over the block's queries of
        the largest sampled score (rounded to bf16 for the transposes; one value for all keys, so the softmax is unchanged)."""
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
            nisa.tensor_scalar(dst=out[:, c:c + P], data=back, op0=nl.multiply, operand0=-inv_sqrt, op1=nl.add, operand1=-MARGIN)
        shift = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=shift, op=nl.maximum, data=out[:, 0:qn], axis=1)
        shifted = nl.ndarray((P, nk), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=shifted, data=bias, op0=nl.add, operand0=shift)
        return shifted

    def _soft_step(block, i, js, s, shifted, acc, den, tot, few):
        """Group i, key tiles js: E = exp(S / sqrt(hd) + shifted bias), straight from PSUM; acc += V_j^T E; den += ones^T E or tot += E.
        ``few``: [E of a full group, the bf16 sum of it and of those after it] and one entry more per further group, until tot takes the sum."""
        qn, vh, w = block[2], block[5], len(js)
        e = nl.ndarray((P, w, QT), dtype=bf16, buffer=nl.sbuf)
        # the tiles of a pair have no masked key, so their bias is the same
        nisa.activation(dst=e[:, :, 0:qn], op=nl.exp, data=s[:, :, 0:qn], scale=inv_sqrt, bias=shifted[:, js[0]:js[0] + 1])
        for a, j in enumerate(js):
            nisa.nc_matmul(dst=acc[:, 0:qn], stationary=vh[:, j, :], moving=e[:, a, 0:qn], accumulate=(j > 0))
        if R and i % R == 0:
            for a, j in enumerate(js):
                nisa.nc_matmul(dst=den[:, 0:qn], stationary=ones, moving=e[:, a, 0:qn], accumulate=(j > 0))
        elif w < W or not FEW:
            nisa.tensor_tensor(dst=tot[:, 0:w, 0:qn], data1=tot[:, 0:w, 0:qn], data2=e[:, :, 0:qn], op=nl.add)
        elif not few:
            few.append(e)
        else:
            if len(few) == 1:
                few.append(nl.ndarray((P, W, QT), dtype=bf16, buffer=nl.sbuf))
            else:
                few.append(None)
            nisa.tensor_tensor(dst=few[1][:, :, 0:qn], data1=few[0 if len(few) == 2 else 1][:, :, 0:qn], data2=e[:, :, 0:qn], op=nl.add)
        if few and (len(few) == FEW or i == len(groups) - 1):
            nisa.tensor_tensor(dst=tot[:, :, 0:qn], data1=tot[:, :, 0:qn], data2=few[min(1, len(few) - 1)][:, :, 0:qn], op=nl.add)
            few.clear()

    def _soft_finish(block, acc, den, tot, dmax):
        """o^T = acc / den to HBM; dmax [1, 1] = the largest row sum of the block's real queries."""
        h, q0, qn = block[:3]
        for i in range(W):  # the same on every partition
            nisa.nc_matmul(dst=den[:, 0:qn], stationary=ones32, moving=tot[:, i, 0:qn], accumulate=(R > 0 or i > 0))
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
        kh, vh = bufs[kv // nprog % len(bufs)]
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
            cur, shifted = nxt, _max_finish(nxt, top)
            nxt, steps = _load(*blocks[i + 1]) if i + 1 < len(blocks) else (None, [])
            top = nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf)
            acc = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)  # o^T (unnormalised) [d, q]
            den = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)  # row sums, the same on every partition
            tot = nl.ndarray((P, W, QT), dtype=f32, buffer=nl.sbuf)  # what VectorE adds, per partition
            nisa.memset(dst=tot, value=0.0)
            few = []
            for i_group, js in enumerate(groups):
                s = _score(cur, js)
                for j in js:
                    for i_step in range(len(steps)):
                        if j == (i_step * GAP if spread else 0):
                            steps[i_step]()
                    c = j - lead
                    if nxt is not None and c >= 0 and c % every == 0 and c // every < nc:
                        _max_step(nxt, c // every, _coarse(nxt, c // every), top)
                _soft_step(cur, i_group, js, s, shifted, acc, den, tot, few)
            _soft_finish(cur, acc, den, tot, dmax[:, i % nb:i % nb + 1])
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
    # Two buffers for K and V take 8 M bytes per partition: at most 98 of the 192 KB. Above that one buffer, and every KV head starts anew.
    TWO = 12288
    # Every R-th group of W key tiles adds its row sums on TensorE, the others on VectorE (R = 0: all of them), there up to FEW full groups in bf16 before
    # the fp32 sum (0: each group in fp32).
    R, FEW = (0, 4) if M > TWO else (8, 0)
    ones = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    ones32 = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones32, value=1.0)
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
    # Masked keys are among the prompt's and in the last tile only (engine.split_lengths): those tiles stay single, each key with its own bias.
    first = -(-ub // P)
    groups = [[j] for j in range(first)] + [list(range(j, min(j + W, nk - 1))) for j in range(first, nk - 1, W)] + [[nk - 1]]
    spread = nk >= 7 * GAP + nc  # else (few keys) the next block's 7 preparation steps all run at the first key tile
    lead = 7 * GAP if spread else 0
    every = (nk - lead) // nc  # then one key block of its sample per that many key tiles of the main loop
    cbias = nl.ndarray((P, nc), dtype=f32, buffer=nl.sbuf)
    for i, a in enumerate(starts):
        nisa.dma_copy(dst=cbias[:, i:i + 1], src=kbias.ap(pattern=[[1 if a < ub else STRIDE, P], [1, 1]], offset=a))
    bufs = [(nl.ndarray((P, M), dtype=bf16, buffer=nl.sbuf), nl.ndarray((P, nk, HD), dtype=bf16, buffer=nl.sbuf)) for _ in range(2 if M <= TWO else 1)]
    mine = [kv for kv in range(nkv) if kv % nprog == pid]
    for kvs in [mine] if len(bufs) == 2 else [[kv] for kv in mine]:
        _pipeline(kvs)
    return oT, den_max
