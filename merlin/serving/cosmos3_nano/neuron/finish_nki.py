"""The second half of a gen layer (o_proj, residual, post-norm, gated MLP, residual) for a rank that holds a quarter of
the tokens and all weights, as one NKI kernel.

``finish(xT, oT, ln2, wo, wm)`` -> x'T with, for x = xT^T and o = oT^T,

    x = x + o @ wo;   h = rmsnorm(x) * ln2;   x' = x + (silu(h @ wg) * (h @ wu)) @ wd

xT, oT and x'T [H, n] bf16, ln2 [H], wo [H, H] bf16, wm [F, 3 H] bf16 = ``pack_mlp(wg, wu, wd)``. n, F and H are multiples
of 64, 128 and 128.

Two programs, each half of the tokens, in passes of at most TW tokens. A pass keeps its tokens in SBUF: the residual stream in
fp32, which is also the accumulator of both row-parallel products, and h in bf16. The weights stream past it once per pass,
behind the matmuls, 128 FFN features at a time: 128 hidden features per partition column, so all three matmuls have the
weights as the stationary side and the tokens as the moving one, and no transpose is needed. The down matmuls of one feature
block run while ScalarE and VectorE form silu(gate) * up of the next.

Everything between the inputs and x'T is fp32, except h, silu(gate) * up and the weights (bf16): one rounding fewer per step than
core.finish_layer in bf16.

``accumulate`` is set on every matmul, and helpers and constants are nested in the entry function, for the reasons given in
gen_attn_nki.py.
"""

import nki.isa as nisa
import nki.language as nl

EPS = 1e-6  # the kernel's RMSNorm epsilon; the engine checks it against the config


def pack_mlp(wg, wu, wd):
    """wg, wu [H, F], wd [F, H] -> [F, 3 H]: row 128 f + p holds what partition p needs of feature block f."""
    import torch

    H, F = wg.shape
    a, b = (w.reshape(H // 128, 128, F // 128, 128).permute(2, 1, 0, 3).reshape(F, H) for w in (wg, wu))
    return torch.cat([a, b, wd], 1).contiguous()


def finish(xT, oT, ln2, wo, wm):
    P, TW, EPS_ = 128, 400, 1e-6
    f32, bf16 = nl.float32, nl.bfloat16

    def _load(src, t0, n):
        t = nl.ndarray((P, nh, n), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=src.ap(pattern=[[N, P], [P * N, nh], [1, n]], offset=t0))
        return t

    def _row_parallel(acc, act, w, n):
        """acc += act @ w for one block of 128 input features: act [128 f, n], w [128 f, H]."""
        for h in range(nh):
            y = nl.ndarray((P, n), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=y, stationary=w[:, h * P:(h + 1) * P], moving=act, accumulate=False)
            nisa.tensor_tensor(dst=acc[:, h, :], data1=acc[:, h, :], data2=y, op=nl.add)

    def _norm(acc, n):
        """h = acc * rsqrt(mean(acc^2) + eps) * ln2, rounded once."""
        sq = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sq, data1=acc[:, 0, :], data2=acc[:, 0, :], op=nl.multiply)
        for h in range(1, nh):
            t = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t, data1=acc[:, h, :], data2=acc[:, h, :], op=nl.multiply)
            nisa.tensor_tensor(dst=sq, data1=sq, data2=t, op=nl.add)
        s = nl.ndarray((P, n), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=s, stationary=ones, moving=sq, accumulate=False)
        r = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=r, op=nl.rsqrt, data=s, scale=1.0 / H, bias=EPS_)
        hT = nl.ndarray((P, nh, n), dtype=bf16, buffer=nl.sbuf)
        for h in range(nh):
            nisa.scalar_tensor_tensor(dst=hT[:, h, :], data=acc[:, h, :], op0=nl.multiply, operand0=ln[:, h:h + 1],
                                      op1=nl.multiply, operand1=r)
        return hT

    def _gate_up(hT, f, n):
        """The matmuls of feature block f: its weights [128, 3 H] and the two PSUM tiles [128 f, n]."""
        w = nl.ndarray((P, 3 * H), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=w, src=wm[f * P:(f + 1) * P, 0:3 * H])
        g = nl.ndarray((P, n), dtype=f32, buffer=nl.psum)
        u = nl.ndarray((P, n), dtype=f32, buffer=nl.psum)
        for h in range(nh):
            nisa.nc_matmul(dst=g, stationary=w[:, h * P:(h + 1) * P], moving=hT[:, h, :], accumulate=(h > 0))
            nisa.nc_matmul(dst=u, stationary=w[:, H + h * P:H + (h + 1) * P], moving=hT[:, h, :], accumulate=(h > 0))
        return w, g, u

    def _act(g, u, n):
        s = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=s, op=nl.silu, data=g)
        a = nl.ndarray((P, n), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=a, data1=s, data2=u, op=nl.multiply)
        return a

    def _pass(t0, n):
        x = _load(xT, t0, n)
        acc = nl.ndarray((P, nh, n), dtype=f32, buffer=nl.sbuf)
        for h in range(nh):
            nisa.tensor_copy(dst=acc[:, h, :], src=x[:, h, :])
        for f in range(nh):
            o = nl.ndarray((P, n), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=o, src=oT[f * P:(f + 1) * P, t0:t0 + n])
            w = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=w, src=wo[f * P:(f + 1) * P, 0:H])
            _row_parallel(acc, o, w, n)
        hT = _norm(acc, n)
        prev = None
        for f in range(nf):
            w, g, u = _gate_up(hT, f, n)
            a = _act(g, u, n)
            if prev is not None:
                _row_parallel(acc, prev[0], prev[1][:, 2 * H:3 * H], n)
            prev = (a, w)
        _row_parallel(acc, prev[0], prev[1][:, 2 * H:3 * H], n)
        out = nl.ndarray((P, nh, n), dtype=bf16, buffer=nl.sbuf)
        for h in range(nh):
            nisa.tensor_copy(dst=out[:, h, :], src=acc[:, h, :])
            nisa.dma_copy(dst=yT[h * P:(h + 1) * P, t0:t0 + n], src=out[:, h, :])

    H, N = xT.shape
    F = wm.shape[0]
    nh, nf = H // P, F // P
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    assert H % P == 0 and F % P == 0 and N % nprog == 0 and tuple(wm.shape) == (F, 3 * H) and tuple(wo.shape) == (H, H), wm.shape
    yT = nl.ndarray((H, N), dtype=bf16, buffer=nl.shared_hbm)
    ln = nl.ndarray((P, nh), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=ln, src=ln2.ap(pattern=[[1, P], [P, nh]], offset=0))
    ones = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    n = N // nprog
    np_ = -(-n // TW)
    cuts = [pid * n + n * i // np_ for i in range(np_ + 1)]
    for a, b in zip(cuts, cuts[1:]):
        _pass(a, b - a)
    return yT
