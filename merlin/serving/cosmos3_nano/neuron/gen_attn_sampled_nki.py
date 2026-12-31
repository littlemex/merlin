"""Gen attention for long calls: ``gen_attn_nki.gen_attn`` with a shift from a sample of the keys, and an overflow statistic.

``gen_attn(qT, kT, v, kbias)`` -> (oT, den). Inputs, oT and the layouts are those of ``gen_attn_nki`` (read it first), and
the last N keys are the generated tokens, the queries themselves, so ``kbias[M - N + i]`` also tells whether query i is
real. den [nkv, blocks of the KV head] fp32: the largest softmax row sum over the real queries of each block.

softmax(S) = exp(S - c) / sum exp(S - c) for any shift c per query, as long as exp neither overflows nor loses the row's
largest terms. The exact kernel takes c = the row maximum, which costs a second scoring pass over all keys. Here c = (the
maximum over all prompt keys and every STRIDE-th generated key) + MARGIN, in units of the exponent:

- The sampled maximum maps to e^-MARGIN. Terms below about e^-87 flush to 0: relative to the row's largest at most
  e^-(87 - MARGIN) each, before the bf16 rounding of c (up to 2.8 at a maximum of 1227).
- A row whose true maximum is far above the sampled one has a huge row sum. The result is good while the sum is at most 1e30:
  a gap of about 69 + MARGIN - log(M) = 125. **The caller must compare den with that limit and compute the call again
  with the exact kernel if any rank exceeds it** (engine.py does). Below it nothing has overflowed: every term is at most the row
  sum, and |V^T E| <= max |v| * row sum. An exp that saturates in bf16 instead of giving inf is above the limit too.

The largest gap over all layers, heads and queries of a real 480p x 93-frame call is 51.8 at stride 32.
On the device, one launch at N, M = 9472, 9600 takes 5.2 ms against 8.1 ms of the exact kernel.

PE work per 128 keys x 512 queries: three matmuls instead of five (scores, V^T E, row sums), plus the sample; the
subtraction is a vector engine pass. The sampling of the next block is spread over the key loop of the current one.

``accumulate`` is set on every matmul, and helpers and constants are nested in the entry function, for the reasons given in
gen_attn_nki.py.
"""

import math

import nki.isa as nisa
import nki.language as nl

P = 128
HD = 128
QT = 512  # moving free dimension limit on trn2
MASKED = -1.0e30


def gen_attn(qT, kT, v, kbias):
    MARGIN = 65.0  # exponent units above the sampled maximum

    def _transpose(dst, src, eye):
        """dst [128, 128] (PSUM) = src^T, bit exact."""
        nisa.nc_matmul(dst=dst, stationary=src, moving=eye, is_transpose=True, accumulate=False)

    # A block is one head and up to 512 queries: (h, q0, qn, qh).
    def _load(h, q0):
        qn = min(QT, N - q0)
        qh = nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=qh[:, 0:qn], src=qT[h * HD:(h + 1) * HD, q0:q0 + qn])
        return h, q0, qn, qh

    def _coarse(block, i):
        """Scores of the i-th 128-key block of the sample: all prompt keys, then every STRIDE-th generated key."""
        qn, qh = block[2], block[3]
        s = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)
        a = starts[i]
        k = kh[:, a:a + P] if a < ub else kh[:, a:a + P * STRIDE:STRIDE]
        nisa.nc_matmul(dst=s[:, 0:qn], stationary=k, moving=qh[:, 0:qn], accumulate=False)
        return s

    def _score(block, j):
        """S^T = K_j Q^T, unscaled, in a new PSUM tile."""
        _, _, qn, qh = block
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
        qn = block[2]
        x = nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=x[:, 0:qn], data1=s[:, 0:qn], data2=shift[:, 0:qn], op=nl.add)
        e = nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=e[:, 0:qn], op=nl.exp, data=x[:, 0:qn], scale=inv_sqrt, bias=bias[:, j:j + 1])
        nisa.nc_matmul(dst=acc[:, 0:qn], stationary=vh[:, j, :], moving=e[:, 0:qn], accumulate=(j > 0))
        nisa.nc_matmul(dst=den[:, 0:qn], stationary=ones, moving=e[:, 0:qn], accumulate=(j > 0))

    def _soft_finish(block, acc, den, dmax):
        """o^T = acc / den to HBM; dmax [1, 1] = the largest row sum of the block's real queries."""
        h, q0, qn, _ = block
        real = nl.ndarray((1, QT), dtype=f32, buffer=nl.sbuf)  # kbias of the queries: 0, or MASKED for padding
        nisa.dma_copy(dst=real[:, 0:qn], src=kbias.ap(pattern=[[1, 1], [1, qn]], offset=ub + q0))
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

    def _pipeline(blocks, dmax):
        """All blocks (h, q0) that share the loaded K and V. One loop over the keys runs the
        softmax of a block and samples the next one."""
        nxt = _load(*blocks[0])
        top = nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf)
        for i in range(nc):
            _max_step(nxt, i, _coarse(nxt, i), top)
        for i in range(len(blocks)):
            cur, shift = nxt, _max_finish(nxt, top)
            nxt = _load(*blocks[i + 1]) if i + 1 < len(blocks) else None
            top = nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf)
            acc = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)  # o^T (unnormalised) [d, q]
            den = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)  # row sums, the same on every partition
            for j in range(nk):
                s = _score(cur, j)
                if nxt is not None and j % every == 0 and j // every < nc:
                    _max_step(nxt, j // every, _coarse(nxt, j // every), top)
                _soft_step(cur, j, s, shift, acc, den)
            _soft_finish(cur, acc, den, dmax[:, i:i + 1])

    f32, bf16 = nl.float32, nl.bfloat16
    N, M = qT.shape[1], kT.shape[1]
    nq, nkv = qT.shape[0] // HD, kT.shape[0] // HD
    g = nq // nkv
    assert N % P == 0 and M % P == 0 and nq % nkv == 0 and tuple(v.shape) == (M, nkv * HD), (qT.shape, kT.shape)
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    nk = M // P
    STRIDE = min(32, N // P)
    inv_sqrt = 1.0 / math.sqrt(HD)

    oT = nl.ndarray((nq * HD, N), dtype=bf16, buffer=nl.shared_hbm)
    nb = g * -(-N // QT)  # blocks per KV head
    den_max = nl.ndarray((nkv, nb), dtype=f32, buffer=nl.shared_hbm)
    ones = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    eye = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.affine_select(dst=eye, pattern=[[-1, P]], channel_multiplier=1, on_true_tile=ones, on_false_value=0.0,
                       cmp_op=nl.equal, offset=0)
    bias = nl.ndarray((P, nk), dtype=f32, buffer=nl.sbuf)  # bias[p, j] of key j * 128 + p
    nisa.dma_copy(dst=bias, src=kbias.ap(pattern=[[1, P], [P, nk]], offset=0))
    ub = M - N
    # first key of each 128-key block of the sample; the last generated window may overlap the one before it
    starts = list(range(0, ub, P)) + [ub + min(a, N - P * STRIDE) for a in range(0, N, P * STRIDE)]
    nc = len(starts)
    every = nk // nc  # one of them per that many key tiles of the main loop
    cbias = nl.ndarray((P, nc), dtype=f32, buffer=nl.sbuf)
    for i, a in enumerate(starts):
        nisa.dma_copy(dst=cbias[:, i:i + 1], src=kbias.ap(pattern=[[1 if a < ub else STRIDE, P], [1, 1]], offset=a))
    kh = nl.ndarray((P, M), dtype=bf16, buffer=nl.sbuf)
    vh = nl.ndarray((P, nk, HD), dtype=bf16, buffer=nl.sbuf)
    for kv in range(nkv):
        if kv % nprog != pid:
            continue
        nisa.dma_copy(dst=kh, src=kT[kv * HD:(kv + 1) * HD, 0:M])
        nisa.dma_copy(dst=vh, src=v.ap(pattern=[[nkv * HD, P], [P * nkv * HD, nk], [1, HD]], offset=kv * HD))
        dmax = nl.ndarray((1, nb), dtype=f32, buffer=nl.sbuf)
        _pipeline([(h, q0) for h in range(kv * g, (kv + 1) * g) for q0 in range(0, N, QT)], dmax)
        nisa.dma_copy(dst=den_max[kv:kv + 1, :], src=dmax)
    return oT, den_max
