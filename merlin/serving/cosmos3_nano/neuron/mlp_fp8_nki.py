"""``mlp_nki.mlp`` with FP8 weights and FP8 activations: TensorE's double_row mode contracts 256 rows per instruction, and half the weight bytes stream past.

``mlp(xT, res, lnh, wm, sm)`` -> res + y^T [H, n] fp32; with x = xT^T,

    h = q8(x * rsqrt(mean(x^2) + eps) * lnh),   a = q8(clamp(silu(h @ wg * sg) * (h @ wu * su))),   y = a @ wd * sd

xT [H, n] bf16; res [H, n] fp32, the residual stream; lnh [H] fp32 = ln2 * s_h; wm [F, 3 H] uint8 = ``pack_mlp`` of E4M3 bytes in Trainium's range (up to 240; uint8 because the compiler
refuses torch's float8_e4m3fn beside its own, NCC_EOCP001); sm [2 F + H] fp32 = (sg, su, sd), one per output channel. ``quantize`` makes the last three.

Each of the two programs computes half of the FFN features, so each has a partial sum of every output block. It sends the other one those of the
blocks that one owns (a half of H) through HBM, rounded to bf16, and adds both partial sums and the stream for its own. One barrier per pass, on
GpSimd, which has nothing else to do; the final sums of a pass run behind the matmuls of the next one.

Scales. The matmuls sum in PSUM without a scale, so each activation has one scale per layer and each weight one per output channel; the latter are operands
of instructions that are there anyway. h: |x| * rsqrt(mean(x^2)) <= sqrt(H), so s_h = 240 / (sqrt(H) max|ln2|) can never overflow. silu * up: the
FP8 checkpoint's calibrated maximum goes to 56, a factor of 4 below the clamp. E4M3 keeps its relative precision down to 1 / 15000 of its largest value,
so finer scales gain little.

Differences from mlp_nki.py besides: four feature blocks per PSUM accumulation of the down product instead of two (VectorE adds half as often), and rows of FP8
activations a multiple of 16 bytes apart, as double_row wants. Helpers and constants are nested in the entry function (the compile cache keys on its source only), and ``accumulate`` is set on every matmul.
"""

import nki.isa as nisa
import nki.language as nl

from .mlp_nki import pack_mlp, unpack_mlp

EPS = 1e-6
TOP = 240.0  # largest finite value of Trainium's e4m3


def quantize(ln2, wg, wu, wd, a_scale: float):
    """(lnh, wm, sm) of the kernel from full BF16 weights [in, out]. ``a_scale``: the FP8 checkpoint's input scale of down_proj (calibrated maximum / 448)."""
    import torch

    from ..model.fp8 import per_channel

    ln = ln2.to(torch.float32)
    s_h = TOP * (1 - 2**-8) / (ln.shape[0] ** 0.5 * float(ln.abs().max()))
    s_a = 1 / (8 * a_scale)
    (g, sg), (u, su), (d, sd) = (per_channel(w) for w in (wg, wu, wd))
    wm = pack_mlp(*(t.view(torch.uint8) for t in (g, u, d)))
    return ln * s_h, wm, torch.cat([sg / s_h, su * (s_a / s_h), sd / s_a]).to(torch.float32)


def host_mlp(x, lnh, wm, sm, eps: float = EPS):
    """The kernel's arithmetic on the host: x [n, H] -> [n, H] FP32."""
    import torch

    from ..model.fp8 import FP8, q8

    F = wm.shape[0]
    wg, wu, wd = (t.contiguous().view(FP8).float() for t in unpack_mlp(wm))
    sg, su, sd = sm[:F], sm[F:2 * F], sm[2 * F:]
    x = x.float()
    h = q8(x * lnh * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))
    a = q8((torch.nn.functional.silu(h @ wg * sg) * su * (h @ wu)).clamp(-TOP, TOP))
    return a @ wd * sd


def mlp(xT, res, lnh, wm, sm):
    P, TW, GR, EPS_, TOP_ = 128, 512, 4, 1e-6, 240.0  # GR: feature blocks per PSUM accumulation of the down product
    f32, bf16, fp8, DR = nl.float32, nl.bfloat16, nl.float8_e4m3, nisa.matmul_perf_mode.double_row

    def _norm(x, n):
        """h = x * lnh * rsqrt(mean(x^2) + eps), rounded once."""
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
        hT = nl.ndarray((P, nh, (n + 15) // 16 * 16), dtype=fp8, buffer=nl.sbuf)
        for h in range(nh):
            nisa.scalar_tensor_tensor(dst=hT[:, h, 0:n], data=x[:, h, :], op0=nl.multiply, operand0=ln[:, h:h + 1],
                                      op1=nl.multiply, operand1=r)
        return hT

    def _act(a, hT, f, n):
        """silu(gate) * up of feature block f: [128 f, n]."""
        w = nl.ndarray((P, 2 * nh, P), dtype=fp8, buffer=nl.sbuf)
        nisa.dma_copy(dst=w, src=wm.ap(pattern=[[3 * H, P], [P, 2 * nh], [1, P]], offset=f * P * 3 * H))
        g = nl.ndarray((P, n), dtype=f32, buffer=nl.psum)
        u = nl.ndarray((P, n), dtype=f32, buffer=nl.psum)
        for h in range(0, nh, 2):
            nisa.nc_matmul(dst=g, stationary=w[:, h:h + 2, :], moving=hT[:, h:h + 2, 0:n], accumulate=(h > 0), perf_mode=DR)
            nisa.nc_matmul(dst=u, stationary=w[:, nh + h:nh + h + 2, :], moving=hT[:, h:h + 2, 0:n], accumulate=(h > 0), perf_mode=DR)
        s = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=s, op=nl.silu, data=g, scale=sgu[:, f:f + 1])
        nisa.scalar_tensor_tensor(dst=s, data=s, op0=nl.multiply, operand0=sgu[:, nf + f:nf + f + 1], op1=nl.multiply, operand1=u)
        nisa.tensor_scalar(dst=a, data=s, op0=nl.minimum, operand0=TOP_, op1=nl.maximum, operand1=-TOP_)

    def _load_down(f0):
        w = nl.ndarray((P, GR, H), dtype=fp8, buffer=nl.sbuf)
        for i in range(GR):
            nisa.dma_copy(dst=w[:, i, :], src=wm[(f0 + i) * P:(f0 + i + 1) * P, 2 * H:3 * H])
        return w

    def _down(acc, acts, w, n):
        for h in range(nh):
            y = nl.ndarray((P, n), dtype=f32, buffer=nl.psum)
            for i in range(0, GR, 2):
                nisa.nc_matmul(dst=y, stationary=w[:, i:i + 2, h * P:(h + 1) * P], moving=acts[:, i:i + 2, 0:n], accumulate=(i > 0), perf_mode=DR)
            nisa.tensor_tensor(dst=acc[:, h, :], data1=acc[:, h, :], data2=y, op=nl.add)

    def _finish(h, mine, t0, n):
        """Output block h (own): stream + (this program's partial sum + the other's)."""
        other = nl.ndarray((P, n), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=other, src=part[h * P:(h + 1) * P, t0:t0 + n])
        x = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=x, src=res[h * P:(h + 1) * P, t0:t0 + n])
        y = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=y, data1=mine, data2=other, op=nl.add)
        nisa.tensor_tensor(dst=y, data1=x, data2=y, op=nl.add)
        nisa.dma_copy(dst=out[h * P:(h + 1) * P, t0:t0 + n], src=y)

    def _pass(t0, n, todo):
        """One pass of tokens. ``todo``: the final sums of the pass before, spread over this one. Returns its own."""
        x = nl.ndarray((P, nh, n), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x, src=xT.ap(pattern=[[N, P], [P * N, nh], [1, n]], offset=t0))
        hT = _norm(x, n)
        acc = nl.ndarray((P, nh, n), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=acc, value=0.0)
        prev = None
        groups = range(pid * nf // 2, (pid + 1) * nf // 2, GR)
        for j, f0 in enumerate(groups):
            w = _load_down(f0)
            acts = nl.ndarray((P, GR, (n + 15) // 16 * 16), dtype=fp8, buffer=nl.sbuf)
            for i in range(GR):
                _act(acts[:, i, 0:n], hT, f0 + i, n)
            if prev is not None:
                _down(acc, *prev, n)
            prev = (acts, w)
            for step in todo[len(todo) * j // len(groups):len(todo) * (j + 1) // len(groups)]:
                step()
        _down(acc, *prev, n)
        first = pid * nh // 2
        for h in range(nh // 2 - first, nh - first):  # the other program's blocks
            y = nl.ndarray((P, n), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=y, data=acc[:, h, :], op0=nl.multiply, operand0=sd[:, h:h + 1])
            nisa.dma_copy(dst=part[h * P:(h + 1) * P, t0:t0 + n], src=y)
        nisa.core_barrier(data=part, cores=(0, 1))
        mine = nl.ndarray((P, nh // 2, n), dtype=bf16, buffer=nl.sbuf)
        for i in range(nh // 2):
            nisa.tensor_scalar(dst=mine[:, i, :], data=acc[:, first + i, :], op0=nl.multiply, operand0=sd[:, first + i:first + i + 1])
        return [lambda i=i: _finish(first + i, mine[:, i, :], t0, n) for i in range(nh // 2)]

    if wm.dtype != fp8:
        wm = wm.view(fp8)
    H, N = xT.shape
    F = wm.shape[0]
    nh, nf = H // P, F // P
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    assert nprog == 2 and tuple(res.shape) == (H, N) and res.dtype == f32, (nprog, res.shape)
    assert H % (2 * P) == 0 and F % (2 * GR * P) == 0 and tuple(wm.shape) == (F, 3 * H) and tuple(sm.shape) == (2 * F + H,), (wm.shape, sm.shape)
    out = nl.ndarray((H, N), dtype=f32, buffer=nl.shared_hbm)
    part = nl.ndarray((H, N), dtype=bf16, buffer=nl.shared_hbm)
    ln = nl.ndarray((P, nh), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ln, src=lnh.ap(pattern=[[1, P], [P, nh]], offset=0))
    sgu = nl.ndarray((P, 2 * nf), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sgu, src=sm.ap(pattern=[[1, P], [P, 2 * nf]], offset=0))
    sd = nl.ndarray((P, nh), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sd, src=sm.ap(pattern=[[1, P], [P, nh]], offset=2 * F))
    ones = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    todo = []
    for t0 in range(0, N, TW):
        todo = _pass(t0, min(TW, N - t0), todo)
    for step in todo:
        step()
    return out
