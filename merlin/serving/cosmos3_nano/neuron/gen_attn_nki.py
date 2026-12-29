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
the partitions through a transpose. Pass 2 recomputes S^T, adds ones^T @ (-max / 128) to it in PSUM, takes
E = exp(S - max) in BF16 and accumulates V^T E and the row sums ones^T E. The maximum is needed: on real activations the
row maxima of this model reach 1227 (93 frames), far outside what a fixed exp offset covers. The key mask is a per-partition bias, so padding costs nothing. PE work per 128 keys x
512 queries: five matmuls. The last two (the subtraction and the row sums) replace vector engine passes, which bounded
the kernel; the subtraction gives the gain, the row sums time the same as split over the vector and GpSimd engines.

The two passes are pipelined over the blocks of all query heads that share a KV head: one loop over the key tiles
issues pass 2 of a block (mostly tensor engine) and pass 1 of the next block (mostly vector engine) together. Each
block keeps its own query, maximum, shift and accumulator tiles, and its own width (the last block of a head may be
short). The arithmetic of a block is that of running the passes one after the other.

Every matmul sets ``accumulate`` explicitly, transposes included (hence ``_transpose`` instead of nisa.nc_transpose, which
cannot): neuronx-cc 2.28 refuses a program that mixes set and unset flags (NCC_ILMM003), and the layer graph around the
kernel has matmuls that set them, so leaving all of the kernel's unset compiles alone but not in the graph.

The helpers are nested in ``gen_attn`` on purpose: libtorch_neuronx_lite caches the compiled kernel on disk under a
hash of ``inspect.getsource(gen_attn)`` alone, so an edit to a module-level helper (or to the constants below) would
silently run the old kernel.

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
    def _transpose(dst, src, eye):
        """dst [128, 128] (PSUM) = src^T, bit exact."""
        nisa.nc_matmul(dst=dst, stationary=src, moving=eye, is_transpose=True, accumulate=False)

    # A block is one head and up to 512 queries: (h, q0, qn, qh).
    def _load(h, q0):
        qn = min(QT, N - q0)
        qh = nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=qh[:, 0:qn], src=qT[h * HD:(h + 1) * HD, q0:q0 + qn])
        return h, q0, qn, qh

    def _score(block, j):
        """S^T = K_j Q^T, unscaled, in a new PSUM tile."""
        _, _, qn, qh = block
        s = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=s[:, 0:qn], stationary=kh[:, j * P:(j + 1) * P], moving=qh[:, 0:qn], accumulate=False)
        return s

    def _max_step(block, j, s, top):
        """Pass 1, key tile j: top = max(top, S + mask)."""
        qn = block[2]
        if j == 0:
            nisa.tensor_scalar(dst=top[:, 0:qn], data=s[:, 0:qn], op0=nl.add, operand0=bias[:, j:j + 1])
        else:
            nisa.scalar_tensor_tensor(dst=top[:, 0:qn], data=s[:, 0:qn], op0=nl.add, operand0=bias[:, j:j + 1],
                                      op1=nl.maximum, operand1=top[:, 0:qn])

    def _max_finish(block, top):
        """-max / 128 over the real keys of q . k (unscaled), per query, the same value on every partition:
        [128, qn] bf16. ones^T @ it is -max, exact: the 128 equal terms carry 8 significant bits each."""
        # Reduce over the partitions. The transposes are bf16: round the maximum to bf16 first; exp(S - max) only needs
        # a value near it (|error| <= 2^-9 relative: 1072 * sqrt(128) / 512 = 24 unscaled, 2.1 in the exponent), and
        # the same value scales every key of the query, so the softmax is unchanged.
        qn = block[2]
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

    def _soft_step(block, j, s, shift, acc, den):
        """Pass 2, key tile j: E = exp(S - max); acc += V_j^T E; den += ones^T E."""
        qn = block[2]
        nisa.nc_matmul(dst=s[:, 0:qn], stationary=ones, moving=shift[:, 0:qn], accumulate=True)  # s - max, in PSUM
        e = nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=e[:, 0:qn], op=nl.exp, data=s[:, 0:qn], scale=inv_sqrt, bias=bias[:, j:j + 1])
        nisa.nc_matmul(dst=acc[:, 0:qn], stationary=vh[:, j, :], moving=e[:, 0:qn], accumulate=(j > 0))
        nisa.nc_matmul(dst=den[:, 0:qn], stationary=ones, moving=e[:, 0:qn], accumulate=(j > 0))

    def _soft_finish(block, acc, den):
        h, q0, qn, _ = block
        rc = nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rc[:, 0:qn], data=den[:, 0:qn])
        out = nl.ndarray((P, QT), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=out[:, 0:qn], data1=acc[:, 0:qn], data2=rc[:, 0:qn], op=nl.multiply)
        nisa.dma_copy(dst=oT[h * HD:(h + 1) * HD, q0:q0 + qn], src=out[:, 0:qn])

    def _pipeline(blocks):
        """All blocks (h, q0) that share the loaded K and V. One loop over the keys runs pass 2 of a block and pass 1
        of the next one, so that the vector engine (maxima) works while the tensor engine does the matmuls."""
        nxt = _load(*blocks[0])
        top = nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf)
        for j in range(nk):
            _max_step(nxt, j, _score(nxt, j), top)
        for i in range(len(blocks)):
            cur, shift = nxt, _max_finish(nxt, top)
            nxt = _load(*blocks[i + 1]) if i + 1 < len(blocks) else None
            top = nl.ndarray((P, QT), dtype=f32, buffer=nl.sbuf)
            acc = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)  # o^T (unnormalised) [d, q]
            den = nl.ndarray((P, QT), dtype=f32, buffer=nl.psum)  # row sums, the same on every partition
            for j in range(nk):
                s = _score(cur, j)
                if nxt is not None:
                    _max_step(nxt, j, _score(nxt, j), top)
                _soft_step(cur, j, s, shift, acc, den)
            _soft_finish(cur, acc, den)

    f32, bf16 = nl.float32, nl.bfloat16
    N, M = qT.shape[1], kT.shape[1]
    nq, nkv = qT.shape[0] // HD, kT.shape[0] // HD
    g = nq // nkv
    assert N % P == 0 and M % P == 0 and nq % nkv == 0 and tuple(v.shape) == (M, nkv * HD), (qT.shape, kT.shape)
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    nk = M // P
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
        _pipeline([(h, q0) for h in range(kv * g, (kv + 1) * g) for q0 in range(0, N, QT)])
    return oT
