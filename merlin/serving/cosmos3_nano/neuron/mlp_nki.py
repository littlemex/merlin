"""Post-norm and gated MLP of a gen layer for a rank that holds a quarter of the tokens and all weights, as one NKI
kernel (long gen calls).

``mlp(xT, ln2, wm)`` -> yT [2, H, n] bf16; with x = xT^T and h = rmsnorm(x) * ln2,

    (yT[0] + yT[1])^T = (silu(h @ wg) * (h @ wu)) @ wd

xT [H, n] bf16, ln2 [H] bf16, wm [F, 3 H] bf16 = ``pack_mlp(wg, wu, wd)``. H is a multiple of 128, F of 512.

Two programs, each half of the FFN features, so each gives a partial sum. The tokens go in passes of
512, the widest moving side of a matmul (TensorE takes about as long for fewer). A pass keeps its tokens in SBUF: h in bf16 and
the sum in fp32. The weights stream past, 128 features at a time and once per pass, as the stationary side of all three
matmuls, so gate, up and down need no transpose. The down matmuls of one group of features run while ScalarE and VectorE
form silu(gate) * up of the next.

Everything is fp32 except h, silu(gate) * up, the weights and the outputs (bf16). The caller adds the two halves
to the residual stream in fp32 and rounds once per layer (engine.split_finish). A first version included x in one half and rounded
the stream three times per layer: error of a 93-frame call against FP32 1.65e-2, against 1.10e-2 now and 1.38e-2 for the unsplit layer.

``accumulate`` is set on every matmul, and helpers and constants are nested in the entry function, for the reasons given in
gen_attn_nki.py.
"""

import nki.isa as nisa
import nki.language as nl

EPS = 1e-6  # the kernel's RMSNorm epsilon; the engine checks it against the config


def pack_mlp(wg, wu, wd):
    """wg, wu [H, F], wd [F, H] -> [F, 3 H]: row 128 f + p holds what partition p needs for feature block f."""
    import torch

    H, F = wg.shape
    a, b = (w.reshape(H // 128, 128, F // 128, 128).permute(2, 1, 0, 3).reshape(F, H) for w in (wg, wu))
    return torch.cat([a, b, wd], 1).contiguous()


def unpack_mlp(wm):
    """(wg, wu, wd) of ``pack_mlp``."""
    F, H = wm.shape[0], wm.shape[1] // 3
    wg, wu = (wm[:, i * H:(i + 1) * H].reshape(F // 128, 128, H // 128, 128).permute(2, 1, 0, 3).reshape(H, F) for i in (0, 1))
    return wg, wu, wm[:, 2 * H:]


def mlp(xT, ln2, wm):
    P, TW, GR, EPS_ = 128, 512, 2, 1e-6  # GR: feature blocks per PSUM accumulation of the down product
    f32, bf16 = nl.float32, nl.bfloat16

    def _norm(x, n):
        """h = x * rsqrt(mean(x^2) + eps) * ln2, rounded once."""
        sq = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sq, data1=x[:, 0, :], data2=x[:, 0, :], op=nl.multiply)
        for h in range(1, nh):
            t = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t, data1=x[:, h, :], data2=x[:, h, :], op=nl.multiply)
            nisa.tensor_tensor(dst=sq, data1=sq, data2=t, op=nl.add)
        s = nl.ndarray((P, n), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=s, stationary=ones, moving=sq, accumulate=False)
        r = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=r, op=nl.rsqrt, data=s, scale=1.0 / H, bias=EPS_)
        hT = nl.ndarray((P, nh, n), dtype=bf16, buffer=nl.sbuf)
        for h in range(nh):
            nisa.scalar_tensor_tensor(dst=hT[:, h, :], data=x[:, h, :], op0=nl.multiply, operand0=ln[:, h:h + 1],
                                      op1=nl.multiply, operand1=r)
        return hT

    def _act(hT, f, n):
        """silu(gate) * up of feature block f: [128 f, n]."""
        w = nl.ndarray((P, 2 * H), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=w, src=wm[f * P:(f + 1) * P, 0:2 * H])
        g = nl.ndarray((P, n), dtype=f32, buffer=nl.psum)
        u = nl.ndarray((P, n), dtype=f32, buffer=nl.psum)
        for h in range(nh):
            nisa.nc_matmul(dst=g, stationary=w[:, h * P:(h + 1) * P], moving=hT[:, h, :], accumulate=(h > 0))
            nisa.nc_matmul(dst=u, stationary=w[:, H + h * P:H + (h + 1) * P], moving=hT[:, h, :], accumulate=(h > 0))
        s = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=s, op=nl.silu, data=g)
        a = nl.ndarray((P, n), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=a, data1=s, data2=u, op=nl.multiply)
        return a

    def _load_down(f0):
        w = nl.ndarray((P, GR, H), dtype=bf16, buffer=nl.sbuf)
        for i in range(GR):
            nisa.dma_copy(dst=w[:, i, :], src=wm[(f0 + i) * P:(f0 + i + 1) * P, 2 * H:3 * H])
        return w

    def _down(acc, acts, w, n):
        for h in range(nh):
            y = nl.ndarray((P, n), dtype=f32, buffer=nl.psum)
            for i in range(GR):
                nisa.nc_matmul(dst=y, stationary=w[:, i, h * P:(h + 1) * P], moving=acts[i], accumulate=(i > 0))
            nisa.tensor_tensor(dst=acc[:, h, :], data1=acc[:, h, :], data2=y, op=nl.add)

    def _pass(half, t0, n):
        x = nl.ndarray((P, nh, n), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x, src=xT.ap(pattern=[[N, P], [P * N, nh], [1, n]], offset=t0))
        hT = _norm(x, n)
        acc = nl.ndarray((P, nh, n), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=acc, value=0.0)
        prev = None
        for f0 in range(half * nf // 2, (half + 1) * nf // 2, GR):
            w = _load_down(f0)
            acts = [_act(hT, f0 + i, n) for i in range(GR)]
            if prev is not None:
                _down(acc, *prev, n)
            prev = (acts, w)
        _down(acc, *prev, n)
        for h in range(nh):
            out = nl.ndarray((P, n), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=out, src=acc[:, h, :])
            nisa.dma_copy(dst=yT[half, h * P:(h + 1) * P, t0:t0 + n], src=out)

    H, N = xT.shape
    F = wm.shape[0]
    nh, nf = H // P, F // P
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    assert nprog <= 2 and H % P == 0 and F % (2 * GR * P) == 0 and tuple(wm.shape) == (F, 3 * H), wm.shape
    yT = nl.ndarray((2, H, N), dtype=bf16, buffer=nl.shared_hbm)
    ln = nl.ndarray((P, nh), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=ln, src=ln2.ap(pattern=[[1, P], [P, nh]], offset=0))
    ones = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    for half in ((pid,) if nprog == 2 else (0, 1)):
        for t0 in range(0, N, TW):
            _pass(half, t0, min(TW, N - t0))
    return yT
