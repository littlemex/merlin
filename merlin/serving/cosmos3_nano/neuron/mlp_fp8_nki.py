"""``mlp_nki.mlp`` with FP8 weights and FP8 activations: TensorE's double_row mode contracts 256 rows per instruction, and half the weight bytes stream past.

``mlp(xT, res, lnh, wm, sm)`` -> res + y^T [H, n] fp32; with x = xT^T,

    h = q8(x * rsqrt(mean(x^2) + eps) * lnh),   a = q8(clamp(silu(h @ wg * sg) * (h @ wu * su))),   y = a @ wd * sd

xT [H, n] bf16; res [H, n] fp32, the residual stream; lnh [H] fp32 = ln2 * s_h; wm [F, 3 H] uint8 = ``pack`` of E4M3 bytes in Trainium's range (up to 240; uint8 because the compiler
refuses torch's float8_e4m3fn beside its own, NCC_EOCP001); sm [2 F + H] fp32 = (sg, su, sd), one per output channel. ``quantize`` makes the last three.

Each of the two programs computes half of the FFN features, so each has a partial sum of every output block. It sends the other one those of the
blocks that one owns (a half of H) through HBM, rounded to bf16, and adds both partial sums and the stream for its own. One barrier per group of passes, on
GpSimd, which has nothing else to do.

A pass (512 tokens) first forms the activations a of all its features and keeps them: in FP8 they take 24 KB per partition at F = 12288. Then the down
product goes output block by output block, each summed over all features in PSUM, so VectorE touches a block once or twice instead of once per group of
features, and no FP32 sums live in SBUF. The blocks of the other program come first. VectorE and
ScalarE have little to do then, so the next pass's input is loaded, normalized and quantized behind the down matmuls.

Passes go in groups of two, an odd one first and alone. A group loads each weight tile from HBM once for both passes; that traffic is about 6% of the
matmuls' energy. The compiler is free to sort a block's matmuls by pass. One barrier per group. Live in SBUF, in KB per
partition at F = 12288, H = 4096: activations 48, the next group's h 32 and its x 32 (one buffer for both passes), down weights 2 x 6, sums and
temporaries about 25: about 150 of 192. PSUM: gate and up of two passes 8 of 16 KB.

Scales. The matmuls sum in PSUM without a scale, so each activation has one scale per layer and each weight one per output channel; the latter are operands
of instructions that are there anyway. h: |x| * rsqrt(mean(x^2)) <= sqrt(H), so s_h = 240 / (sqrt(H) max|ln2|) can never overflow. silu * up: the
FP8 checkpoint's calibrated maximum goes to 56, a factor of 4 below the clamp. E4M3 keeps its relative precision down to 1 / 15000 of its largest value,
so finer scales gain little.

Rows of FP8 activations are a multiple of 16 bytes apart, as double_row wants. Helpers and constants are nested in the entry function (the compile cache
keys on its source only), and ``accumulate`` is set on every matmul.
"""

import nki.isa as nisa
import nki.language as nl

from .linear_fp8_nki import pack_linear, unpack_linear

EPS = 1e-6
TOP = 240.0  # largest finite value of Trainium's e4m3


def pack(wg, wu, wd):
    """wg, wu [H, F], wd [F, H] -> [F, 3 H], same dtype: in memory first F rows of 2 H, row 128 f + p what partition p needs for feature block f of gate
    and up, then ``pack_linear(wd)`` [H, F]."""
    import torch

    H, F = wg.shape
    return torch.cat([torch.cat([pack_linear(wg), pack_linear(wu)], 1).reshape(-1), pack_linear(wd).reshape(-1)]).reshape(F, 3 * H)


def unpack(wm):
    """(wg, wu, wd) of ``pack``."""
    F, H = wm.shape[0], wm.shape[1] // 3
    gu, d = wm.reshape(-1).split([2 * F * H, F * H])
    gu = gu.reshape(F, 2 * H)
    return unpack_linear(gu[:, :H]), unpack_linear(gu[:, H:]), unpack_linear(d.reshape(H, F))


def quantize(ln2, wg, wu, wd, a_scale: float):
    """(lnh, wm, sm) of the kernel from full BF16 weights [in, out]. ``a_scale``: the FP8 checkpoint's input scale of down_proj (calibrated maximum / 448)."""
    import torch

    from ..model.fp8 import per_channel

    ln = ln2.to(torch.float32)
    s_h = TOP * (1 - 2**-8) / (ln.shape[0] ** 0.5 * float(ln.abs().max()))
    s_a = 1 / (8 * a_scale)
    (g, sg), (u, su), (d, sd) = (per_channel(w) for w in (wg, wu, wd))
    wm = pack(*(t.view(torch.uint8) for t in (g, u, d)))
    return ln * s_h, wm, torch.cat([sg / s_h, su * (s_a / s_h), sd / s_a]).to(torch.float32)


def host_mlp(x, lnh, wm, sm, eps: float = EPS):
    """The kernel's arithmetic on the host: x [n, H] -> [n, H] FP32."""
    import torch

    from ..model.fp8 import FP8, q8

    F = wm.shape[0]
    wg, wu, wd = (t.contiguous().view(FP8).float() for t in unpack(wm))
    sg, su, sd = sm[:F], sm[F:2 * F], sm[2 * F:]
    x = x.float()
    h = q8(x * lnh * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))
    a = q8((torch.nn.functional.silu(h @ wg * sg) * su * (h @ wu)).clamp(-TOP, TOP))
    return a @ wd * sd


def mlp(xT, res, lnh, wm, sm):
    P, TW, LD, EPS_, TOP_ = 128, 512, 8, 1e-6, 240.0  # LD: feature blocks of x per load
    f32, bf16, fp8, DR = nl.float32, nl.bfloat16, nl.float8_e4m3, nisa.matmul_perf_mode.double_row

    def _prepare(t0, n, x):
        """(hT [128, nh, n] fp8, steps): h = x * lnh * rsqrt(mean(x^2) + eps), rounded once, when the steps have run in order. ``x``: room for the input."""
        sq, r = (nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf) for _ in range(2))
        hT = nl.ndarray((P, nh, (n + 15) // 16 * 16), dtype=fp8, buffer=nl.sbuf)

        def load(h0):
            m = min(LD, nh - h0)
            nisa.dma_copy(dst=x[:, h0:h0 + m, 0:n], src=xT.ap(pattern=[[N, P], [P * N, m], [1, n]], offset=h0 * P * N + t0))

        def square(h):
            if h == 0:
                nisa.tensor_tensor(dst=sq, data1=x[:, 0, 0:n], data2=x[:, 0, 0:n], op=nl.multiply)
                return
            t = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t, data1=x[:, h, 0:n], data2=x[:, h, 0:n], op=nl.multiply)
            nisa.tensor_tensor(dst=sq, data1=sq, data2=t, op=nl.add)

        def rms():
            s = nl.ndarray((P, n), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=s, stationary=ones, moving=sq, accumulate=False)
            nisa.activation(dst=r, op=nl.rsqrt, data=s, scale=1.0 / H, bias=EPS_)

        def scale(h):
            nisa.scalar_tensor_tensor(dst=hT[:, h, 0:n], data=x[:, h, 0:n], op0=nl.multiply, operand0=ln[:, h:h + 1],
                                      op1=nl.multiply, operand1=r)

        steps = [lambda: load(0)]
        for h in range(nh):
            if h % LD == 0 and h + LD < nh:  # one load ahead
                steps.append(lambda h=h: load(h + LD))
            steps.append(lambda h=h: square(h))
        return hT, steps + [rms] + [lambda h=h: scale(h) for h in range(nh)]

    def _prepare_group(group):
        """([hT of each pass], steps). The passes share one x and take turns; the second one's first load follows the first one's last use of that part of x."""
        x = nl.ndarray((P, nh, max(n for _, n in group)), dtype=bf16, buffer=nl.sbuf)
        hTs, steps = [], []
        for t0, n in group:
            hT, own = _prepare(t0, n, x)
            hTs.append(hT)
            if steps:
                steps.insert(len(steps) - nh + min(LD, nh), own.pop(0))
            steps += own
        return hTs, steps

    def _load_up(i):
        """Gate and up weights of this program's feature block i."""
        w = nl.ndarray((P, 2 * nh, P), dtype=fp8, buffer=nl.sbuf)
        nisa.dma_copy(dst=w, src=wm.ap(pattern=[[2 * H, P], [P, 2 * nh], [1, P]], offset=(f0 + i) * P * 2 * H))
        return w

    def _act(acts, w, hTs, i, group):
        """acts[k][:, i] [128, n] = silu(gate) * up of this program's feature block i, for each pass k."""
        gu = [[nl.ndarray((P, n), dtype=f32, buffer=nl.psum) for _, n in group] for _ in range(2)]
        for h in range(0, nh, 2):
            for c, ys in enumerate(gu):
                for y, hT, (_, n) in zip(ys, hTs, group):
                    nisa.nc_matmul(dst=y, stationary=w[:, c * nh + h:c * nh + h + 2, :], moving=hT[:, h:h + 2, 0:n], accumulate=(h > 0), perf_mode=DR)
        for g, u, a, (_, n) in zip(*gu, acts, group):
            s = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=s, op=nl.silu, data=g, scale=sgu[:, f0 + i:f0 + i + 1])
            nisa.scalar_tensor_tensor(dst=s, data=s, op0=nl.multiply, operand0=sgu[:, nf + f0 + i:nf + f0 + i + 1], op1=nl.multiply, operand1=u)
            nisa.tensor_scalar(dst=a[:, i, 0:n], data=s, op0=nl.minimum, operand0=TOP_, op1=nl.maximum, operand1=-TOP_)

    def _load_down(h):
        """Down weights of output block h for this program's features."""
        w = nl.ndarray((P, mf, P), dtype=fp8, buffer=nl.sbuf)
        nisa.dma_copy(dst=w, src=wm.ap(pattern=[[F, P], [P, mf], [1, P]], offset=2 * F * H + h * P * F + f0 * P))
        return w

    def _load_sums(h, t0, n):
        """What block h (own) is added to: the other program's partial sum and the stream."""
        other = nl.ndarray((P, n), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=other, src=part[h * P:(h + 1) * P, t0:t0 + n])
        x = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=x, src=res[h * P:(h + 1) * P, t0:t0 + n])
        return other, x

    def _down(acts, w, group):
        """This program's partial sum of an output block, without its scale, for each pass."""
        ys = [nl.ndarray((P, n), dtype=f32, buffer=nl.psum) for _, n in group]
        for i in range(0, mf, 2):
            for y, a, (_, n) in zip(ys, acts, group):
                nisa.nc_matmul(dst=y, stationary=w[:, i:i + 2, :], moving=a[:, i:i + 2, 0:n], accumulate=(i > 0), perf_mode=DR)
        return ys

    def _group(group, hTs, w, steps, more):
        """One or two passes of tokens from their inputs hTs and first weights w. ``steps``: the next group's preparation, spread over the down
        matmuls. Returns the next group's first weights, if there are ``more`` groups."""
        def ahead(j):
            """After j of the nh output blocks. All steps are done one block before the end."""
            while steps and total - len(steps) < -(-total * j // (nh - 1)):
                steps.pop(0)()

        total = len(steps)
        acts = [nl.ndarray((P, mf, (n + 15) // 16 * 16), dtype=fp8, buffer=nl.sbuf) for _, n in group]
        for i in range(mf):  # the next weights are on their way while a block's matmuls run
            nxt = _load_up(i + 1) if i + 1 < mf else _load_down(theirs[0])
            _act(acts, w, hTs, i, group)
            w = nxt
        for j, h in enumerate(theirs):
            nxt = _load_down((theirs + mine)[j + 1])
            for y, (t0, n) in zip(_down(acts, w, group), group):
                t = nl.ndarray((P, n), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=t, data=y, op0=nl.multiply, operand0=sd[:, h:h + 1])
                nisa.dma_copy(dst=part[h * P:(h + 1) * P, t0:t0 + n], src=t)
            w = nxt
            ahead(j + 1)
        nisa.core_barrier(data=part, cores=(0, 1))
        sums = [_load_sums(mine[0], *p) for p in group]
        for j, h in enumerate(mine):
            last = j + 1 == len(mine)
            if last:
                nxt, after = _load_up(0) if more else None, None
            else:
                nxt, after = _load_down(mine[j + 1]), [_load_sums(mine[j + 1], *p) for p in group]
            for y, (other, x), (t0, n) in zip(_down(acts, w, group), sums, group):
                t = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=t, data=y, op0=nl.multiply, operand0=sd[:, h:h + 1], op1=nl.add, operand1=other)
                nisa.tensor_tensor(dst=t, data1=x, data2=t, op=nl.add)
                nisa.dma_copy(dst=out[h * P:(h + 1) * P, t0:t0 + n], src=t)
            w, sums = nxt, after
            ahead(len(theirs) + j + 1)
        return w

    if wm.dtype != fp8:
        wm = wm.view(fp8)
    H, N = xT.shape
    F = wm.shape[0]
    nh, nf = H // P, F // P
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    assert nprog == 2 and tuple(res.shape) == (H, N) and res.dtype == f32, (nprog, res.shape)
    assert H % (2 * P) == 0 and F % (4 * P) == 0 and tuple(wm.shape) == (F, 3 * H) and tuple(sm.shape) == (2 * F + H,), (wm.shape, sm.shape)
    mf, f0 = nf // 2, pid * nf // 2  # this program's feature blocks: f0 .. f0 + mf
    mine = list(range(pid * nh // 2, (pid + 1) * nh // 2))  # the output blocks it finishes
    theirs = [h for h in range(nh) if h not in mine]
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
    passes = [(t0, min(TW, N - t0)) for t0 in range(0, N, TW)]
    odd = len(passes) % 2
    groups = [passes[:1]] * odd + [passes[i:i + 2] for i in range(odd, len(passes), 2)]
    hTs, steps = _prepare_group(groups[0])
    for step in steps:
        step()
    w = _load_up(0)
    for i, group in enumerate(groups):
        more = i + 1 < len(groups)
        hTs1, steps = _prepare_group(groups[i + 1]) if more else (None, [])
        w = _group(group, hTs, w, steps, more)
        hTs = hTs1
    return out
