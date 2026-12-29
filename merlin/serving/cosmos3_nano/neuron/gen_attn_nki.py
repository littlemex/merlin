"""Flash-style gen attention: q [N] over all M = Ub + Nb keys of one TP rank, scores never leave SBUF / PSUM.

``gen_attn(qT, kT, v, kbias)`` -> oT, the math of ``model.core.attend`` with a key mask:

    o[h, n] = sum_m softmax_m(q[h, n] . k[g, m] / sqrt(hd) masked) * v[g, m]        g = h // (nq / nkv)

    qT     [nq * 128, N]   bf16   queries, feature-major (head h = rows h * 128 ..), N a multiple of 128
    kT     [nkv * 128, M]  bf16   keys, feature-major, M a multiple of 128
    v      [M, nkv * 128]  bf16   values
    kbias  [M, 1]          fp32   -OFFSET for a real key, MASKED for a padded one
    oT     [nq * 128, N]   bf16

One pass, no running maximum: exp(s - OFFSET) is finite and non-zero for a row whose largest score lies in about
(OFFSET - 87, OFFSET + 88 - ln M); the scores of this model are bounded by its q / k RMSNorm scales, and the caller
checks the range on real activations (tests and bench). The key mask is the same per-key bias (partitions are keys in
the S^T orientation), so padding costs nothing. PE work per 128 keys x 512 queries: K Q^T and V^T E^T, one weight load
each (orientation of flux3_action's ``_attn_chunk_ot``).

LNC=2: the two programs take the KV heads (each with its nq / nkv query heads); they share no intermediate.
"""

import math

import nki.isa as nisa
import nki.language as nl

P = 128
HD = 128
QT = 512  # moving free dimension limit on trn2
OFFSET = 40.0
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
                _chunk(oT, h, q0, qn, qh, kh, vh, bias, ones, nk, inv_sqrt, vec, gps, f32, bf16)
    return oT


def _chunk(oT, h, q0, qn, qh, kh, vh, bias, ones, nk, inv_sqrt, vec, gps, f32, bf16):
    """One head, one block of up to 512 queries, all keys."""
    acc = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)  # o^T (unnormalised) [d, q]
    sums = [nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    nsum = min(2, nk)
    for j in range(nk):
        s = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=s[:, 0:qn], stationary=kh[:, j * P:(j + 1) * P], moving=qh[:, 0:qn])
        e = nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf)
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
    nisa.nc_matmul(dst=den[:, 0:qn], stationary=ones, moving=hi[:, 0:qn])
    nisa.nc_matmul(dst=den[:, 0:qn], stationary=ones, moving=lo[:, 0:qn], accumulate=True)
    rc = nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rc[:, 0:qn], data=den[:, 0:qn])
    out = nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=out[:, 0:qn], data1=acc[:, 0:qn], data2=rc[:, 0:qn], op=nl.multiply)
    nisa.dma_copy(dst=oT[h * HD:(h + 1) * HD, q0:q0 + qn], src=out[:, 0:qn])
