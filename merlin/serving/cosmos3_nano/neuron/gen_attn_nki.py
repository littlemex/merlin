"""Flash-style gen attention: q [N] over all M = Ub + Nb keys of one TP rank, scores never leave SBUF / PSUM.

``gen_attn(qT, kT, v, kbias)`` -> oT, the math of ``model.core.attend`` with a key mask:

    o[h, n] = sum_m softmax_m(q[h, n] . k[g, m] / sqrt(hd) masked) * v[g, m]        g = h // (nq / nkv)

    qT     [nq * 128, N]   bf16   queries, feature-major (head h = rows h * 128 ..), N a multiple of 128
    kT     [nkv * 128, M]  bf16   keys, feature-major, M a multiple of 128
    v      [M, nkv * 128]  bf16   values
    kbias  [M, 1]          fp32   0 for a real key, MASKED for a padded one
    oT     [nq * 128, N]   bf16

Two passes over the keys per block of up to 512 queries. Pass 1 finds every query's largest score: S^T = K Q^T has the
keys on the partitions, so it keeps an elementwise maximum over the key tiles and reduces that one [128, 512] tile over
the partitions through a transpose. Pass 2 recomputes S^T, takes E = exp(S - max) in BF16 and accumulates V^T E and the
row sums. The maximum is needed: on real activations the row maxima of this model reach 1072 (T2I 480p), far outside
what a fixed exp offset covers. The key mask is a per-partition bias, so padding costs nothing. PE work per 128 keys x
512 queries: three matmuls.

Every matmul sets ``accumulate`` explicitly, transposes included (hence ``_transpose`` instead of nisa.nc_transpose, which
cannot): neuronx-cc 2.28 refuses a program that mixes set and unset flags (NCC_ILMM003), and the layer graph around the
kernel has matmuls that set them, so leaving all of the kernel's unset compiles alone but not in the graph.

LNC=2: the two programs take the KV heads (each with its nq / nkv query heads); they share no intermediate.
"""

import math

import nki.isa as nisa
import nki.language as nl

P = 128
HD = 128
QT = 512  # moving free dimension limit on trn2
MASKED = -1.0e30


def gen_attn(qT, kT, v, kbias):
    f32, bf16 = nl.float32, nl.bfloat16
    N, M = qT.shape[1], kT.shape[1]
    nq, nkv = qT.shape[0] // HD, kT.shape[0] // HD
    g = nq // nkv
    assert N % P == 0 and M % P == 0 and nq % nkv == 0 and tuple(v.shape) == (M, nkv * HD), (qT.shape, kT.shape)
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    nk = M // P
    vec, gps = nisa.engine.vector, nisa.engine.gpsimd
    inv_sqrt = 1.0 / math.sqrt(HD)

    oT = nl.ndarray((nq * HD, N), dtype=bf16, buffer=nl.shared_hbm)
    ones = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    eye = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.affine_select(dst=eye, pattern=[[-1, P]], channel_multiplier=1, on_true_tile=ones, on_false_value=0.0,
                       cmp_op=nl.equal, offset=0)
    bias = nl.ndarray((P, nk), dtype=f32, buffer=nl.sbuf)  # bias[p, j] of key j * 128 + p
    nisa.dma_copy(dst=bias, src=kbias.ap(pattern=[[1, P], [P, nk]], offset=0))
    kh = nl.ndarray((P, M), dtype=bf16, buffer=nl.sbuf)
    vh = nl.ndarray((P, nk, HD), dtype=bf16, buffer=nl.sbuf)
    for kv in range(nkv):
        if kv % nprog != pid:
            continue
        nisa.dma_copy(dst=kh, src=kT[kv * HD:(kv + 1) * HD, 0:M])
        nisa.dma_copy(dst=vh, src=v.ap(pattern=[[nkv * HD, P], [P * nkv * HD, nk], [1, HD]], offset=kv * HD))
        for h in range(kv * g, (kv + 1) * g):
            for q0 in range(0, N, QT):
                qn = min(QT, N - q0)
                qh = nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=qh[:, 0:qn], src=qT[h * HD:(h + 1) * HD, q0:q0 + qn])
                _chunk(oT, h, q0, qn, qh, kh, vh, bias, ones, eye, nk, inv_sqrt, vec, gps, f32, bf16)
    return oT


def _transpose(dst, src, eye):
    """dst [128, 128] (PSUM) = src^T, bit exact."""
    nisa.nc_matmul(dst=dst, stationary=src, moving=eye, is_transpose=True, accumulate=False)


def _row_max(qn, qh, kh, bias, eye, nk, f32, bf16):
    """-max / 128 over the real keys of q . k (unscaled), per query, the same value on every partition: [128, qn] bf16.
    ones^T @ it is -max, exact: the 128 equal terms carry 8 significant bits each."""
    top = nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf)
    for j in range(nk):
        s = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=s[:, 0:qn], stationary=kh[:, j * P:(j + 1) * P], moving=qh[:, 0:qn], accumulate=False)
        if j == 0:
            nisa.tensor_scalar(dst=top[:, 0:qn], data=s[:, 0:qn], op0=nl.add, operand0=bias[:, j:j + 1])
        else:
            nisa.scalar_tensor_tensor(dst=top[:, 0:qn], data=s[:, 0:qn], op0=nl.add, operand0=bias[:, j:j + 1],
                                      op1=nl.maximum, operand1=top[:, 0:qn])
    # Reduce over the partitions. The transposes are bf16: round the maximum to bf16 first; exp(S - max) only needs a
    # value near it (|error| <= 2^-9 relative: 1072 * sqrt(128) / 512 = 24 unscaled, 2.1 in the exponent), and the same
    # value scales every key of the query, so the softmax is unchanged.
    out = nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf)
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
        nisa.tensor_scalar(dst=out[:, c:c + P], data=back, op0=nl.multiply, operand0=-1.0 / P)
    return out


def _chunk(oT, h, q0, qn, qh, kh, vh, bias, ones, eye, nk, inv_sqrt, vec, gps, f32, bf16):
    """One head, one block of up to 512 queries, all keys."""
    acc = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)  # o^T (unnormalised) [d, q]
    shift = _row_max(qn, qh, kh, bias, eye, nk, f32, bf16)
    sums = [nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    nsum = min(2, nk)
    for j in range(nk):
        s = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=s[:, 0:qn], stationary=kh[:, j * P:(j + 1) * P], moving=qh[:, 0:qn], accumulate=False)
        e = nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf)
        nisa.nc_matmul(dst=s[:, 0:qn], stationary=ones, moving=shift[:, 0:qn], accumulate=True)  # s - max, in PSUM
        nisa.activation(dst=e[:, 0:qn], op=nl.exp, data=s[:, 0:qn], scale=inv_sqrt, bias=bias[:, j:j + 1])
        nisa.nc_matmul(dst=acc[:, 0:qn], stationary=vh[:, j, :], moving=e[:, 0:qn], accumulate=(j > 0))
        w = j % 2
        eng = gps if w else vec
        if j < 2:
            nisa.tensor_copy(dst=sums[w][:, 0:qn], src=e[:, 0:qn], engine=eng)
        else:
            nisa.tensor_tensor(dst=sums[w][:, 0:qn], data1=sums[w][:, 0:qn], data2=e[:, 0:qn], op=nl.add, engine=eng)
    if nsum == 2:
        nisa.tensor_tensor(dst=sums[0][:, 0:qn], data1=sums[0][:, 0:qn], data2=sums[1][:, 0:qn], op=nl.add)
    # Sum over the 128 partitions and broadcast it back: a ones matmul on a bf16 hi / lo split of the fp32 sums.
    hi = nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf)
    lo = nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=hi[:, 0:qn], src=sums[0][:, 0:qn])
    nisa.tensor_tensor(dst=lo[:, 0:qn], data1=sums[0][:, 0:qn], data2=hi[:, 0:qn], op=nl.subtract)
    den = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=den[:, 0:qn], stationary=ones, moving=hi[:, 0:qn], accumulate=False)
    nisa.nc_matmul(dst=den[:, 0:qn], stationary=ones, moving=lo[:, 0:qn], accumulate=True)
    rc = nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rc[:, 0:qn], data=den[:, 0:qn])
    out = nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=out[:, 0:qn], data1=acc[:, 0:qn], data2=rc[:, 0:qn], op=nl.multiply)
    nisa.dma_copy(dst=oT[h * HD:(h + 1) * HD, q0:q0 + qn], src=out[:, 0:qn])
