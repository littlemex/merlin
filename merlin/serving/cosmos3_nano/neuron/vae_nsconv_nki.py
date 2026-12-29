"""Norm + SiLU + causal 3 x 3 x 3 convolution of the VAE decoder's residual blocks on one strip of the width, as one kernel.

``nsconv3d(x, halo, cache, cache_halo, gamma, w, b, res=None)`` -> (y, edges, new cache). y is the convolution of
[cache, silu(gamma * x / |x|)] in time, padded with the neighbours' columns in width and with zeros in height, plus ``res``:

    x           [Cin, T, H, W]        bf16  as it comes, before the norm
    halo        [2, Cin, T, H]        bf16  the left and right neighbours' columns of x; zeros at the frame's edges
    cache       [Cin, 2, H, W]        bf16  the two frames before x, normalized and activated
    cache_halo  [2, Cin, 2, H]        bf16  its neighbour columns
    gamma       [Cin, 1]              fp32  the norm's scale times its gamma
    w           [Cin, 3, 3, 3, Cout]  bf16  ``pack_weight``
    b           [Cout, 1]             fp32
    res         [Cout, T, H, W]       bf16  the residual to add, or None
    y           [Cout, T, H, W]       bf16
    edges       [2, Cout, T, H]       bf16  y's last and first column, what the right and the left neighbour need: they leave SBUF
                                            packed, where taking them from y in HBM would gather 2-byte pieces
    new cache   [Cin, 2, H, W]        bf16  the last two frames of [cache, silu(...)]

Cin and Cout are multiples of 128. Channels lie on the partitions, torch's own order. Nothing is padded or concatenated in HBM: every
input is loaded into its place in one window [T' + 2, rows + 2, W + 2] in SBUF, and x is normalized there. A matmul of the squares
with a matrix of ones sums them over the channels and leaves the sum on every partition, so the norm needs no transpose.

The convolution is a chain of matmuls into one PSUM tile: a tap (dt, dy, dx) is an address offset into the window. For a box of output
pixels of at most 512 (one PSUM bank)

    y[ko] = sum over taps and ki of w[ki, tap, ko]^T @ window[ki][box shifted by the tap]

LNC=2: the two programs take half of the rows each. All weights stay in SBUF when they fit; otherwise the output channels are done in
turns and the input is read once per turn.

All helpers are nested in ``nsconv3d`` on purpose: libtorch_neuronx_lite caches the compiled kernel under a hash of
``inspect.getsource(nsconv3d)`` alone, so an edit to a module-level helper would silently run the old kernel. ``accumulate`` is set on
every matmul because neuronx-cc refuses a graph that mixes set and unset flags (NCC_ILMM003).
"""

import nki.isa as nisa
import nki.language as nl


def pack_weight(w):
    """torch [Cout, Cin, 3, 3, 3] -> [Cin, 3, 3, 3, Cout]."""
    return w.permute(1, 2, 3, 4, 0).contiguous()


def supported(cin: int, cout: int, width: int) -> bool:
    return cin % 128 == 0 and cout % 128 == 0 and 0 < width <= 512


def nsconv3d(x, halo, cache, cache_halo, gamma, w, b, res=None):
    P, FMAX, K = 128, 512, 3  # partitions; moving free dimension limit on trn2; kernel size
    W_BYTES, X_BYTES = 60 * 1024, 60 * 1024  # SBUF budget per partition: weights of a turn, one input window
    BANKS = 4  # PSUM tiles in flight, of 8
    f32, bf16 = nl.float32, nl.bfloat16
    Cin, T, H, W = x.shape
    Cout = w.shape[4]
    assert Cin % P == 0 and Cout % P == 0 and w.shape[0] == Cin and W <= FMAX, (x.shape, w.shape)
    assert tuple(cache.shape) == (Cin, K - 1, H, W) and tuple(halo.shape) == (2, Cin, T, H), (cache.shape, halo.shape)
    ni, no = Cin // P, Cout // P
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    half = -(-H // nprog)
    lo, hi = min(H, pid * half), min(H, (pid + 1) * half)

    def _boxes(nt, nr, nc):
        """Cover [nt, nr, nc] with the fewest boxes (t, dt, r, dr, c, dc) of at most FMAX elements."""
        def plane(c, m):
            best = None
            for dt in range(1, nt + 1):
                dr = min(nr, FMAX // (m * dt))
                if dr and (best is None or -(-nt // dt) * -(-nr // dr) < len(best)):
                    best = [(t, min(dt, nt - t), r, min(dr, nr - r), c, m) for r in range(0, nr, dr) for t in range(0, nt, dt)]
            return best
        best = plane(0, nc)
        for c in range(8, nc, 8):
            two = plane(0, c) + plane(c, nc - c)
            if len(two) < len(best):
                best = two
        return best

    def _plan(rows):
        """Frames and rows per window: the least work, counted in matmuls, that fits X_BYTES."""
        best = None
        for nt in range(1, T + 1):
            fit = X_BYTES // (2 * ni * (nt + K - 1) * (W + 2)) - (K - 1)
            for nr in range(1, min(fit, rows) + 1):
                n = len(_boxes(nt, nr, W)) * K ** 3 * no + 4 * (nt + K - 1) * (nr + K - 1) * W / FMAX
                n *= -(-T // nt) * -(-rows // nr)
                if best is None or n < best[0]:
                    best = (n, nt, nr)
        assert best is not None, (x.shape, X_BYTES)
        return best[1:]

    y = nl.ndarray((Cout, T, H, W), dtype=bf16, buffer=nl.shared_hbm)
    edges = nl.ndarray((2, Cout, T, H), dtype=bf16, buffer=nl.shared_hbm)
    kept = nl.ndarray((Cin, K - 1, H, W), dtype=bf16, buffer=nl.shared_hbm)
    bias = nl.ndarray((P, no), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bias, src=b.ap(pattern=[[1, P], [P, no]], offset=0))
    scale = nl.ndarray((P, ni), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=scale, src=gamma.ap(pattern=[[1, P], [P, ni]], offset=0))
    ones = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)

    def _normalize(src, dst):
        """silu(gamma * v / |v|) of one box, given as a view per ki; at most FMAX elements. src may be dst."""
        shape = tuple(src[0].shape)
        total = nl.ndarray(shape, dtype=f32, buffer=nl.psum)
        for ki in range(ni):
            sq = nl.ndarray(shape, dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=sq, data1=src[ki], data2=src[ki], op=nl.multiply)
            nisa.nc_matmul(dst=total, stationary=ones, moving=sq, accumulate=ki > 0)
        inv = nl.ndarray(shape, dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=inv, op=nl.rsqrt, data=total, bias=1e-24)  # F.normalize's eps, 1e-12, squared; rsqrt takes 2^-87 and up
        for ki in range(ni):
            unit = nl.ndarray(shape, dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=unit, data1=src[ki], data2=inv, op=nl.multiply)
            nisa.activation(dst=dst[ki], op=nl.silu, data=unit, scale=scale[:, ki:ki + 1])

    def _window(t0, nt, r0, nr):
        """Frames t0 - 2 .. t0 + nt and rows r0 - 1 .. r0 + nr of the padded, normalized input, one tile per ki."""
        top, bottom = int(r0 == 0), int(r0 + nr == H)  # rows of zeros
        ra, rb = r0 - 1 + top, r0 + nr + 1 - bottom
        n, nf = rb - ra, nt + K - 1
        old = max(0, K - 1 - t0)  # frames that come from the cache; they are its last ones
        fa = t0 - (K - 1) + old  # the first frame of x
        new = nf - old
        win, cols = [], []
        for ki in range(ni):
            p = slice(ki * P, (ki + 1) * P)
            v = nl.ndarray((P, nf, nr + K - 1, W + K - 1), dtype=bf16, buffer=nl.sbuf)
            if top:
                nisa.memset(dst=v[:, :, 0:1, :], value=0.0)
            if bottom:
                nisa.memset(dst=v[:, :, nr + 1:nr + 2, :], value=0.0)
            if old:
                nisa.dma_copy(dst=v[:, 0:old, top:top + n, 1:W + 1], src=cache[p, K - 1 - old:K - 1, ra:rb, :])
            nisa.dma_copy(dst=v[:, old:nf, top:top + n, 1:W + 1], src=x[p, fa:fa + new, ra:rb, :])
            side = []
            for s in range(2):
                c = s * (W + 1)
                if old:
                    e = nl.ndarray((P, old, n, 1), dtype=bf16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=e[:, :, :, 0], src=cache_halo[s, p, K - 1 - old:K - 1, ra:rb])
                    nisa.tensor_copy(dst=v[:, 0:old, top:top + n, c:c + 1], src=e)
                e = nl.ndarray((P, new, n, 1), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=e[:, :, :, 0], src=halo[s, p, fa:fa + new, ra:rb])
                side.append(e)
            win.append(v)
            cols.append(side)
        for t, dt, r, dr, c, dc in _boxes(new, n, W):
            box = [v[:, old + t:old + t + dt, top + r:top + r + dr, 1 + c:1 + c + dc] for v in win]
            _normalize(box, box)
        for s in range(2):
            c = s * (W + 1)
            for t, dt, r, dr, _, _ in _boxes(new, n, 1):
                _normalize([cols[ki][s][:, t:t + dt, r:r + dr, :] for ki in range(ni)],
                           [v[:, old + t:old + t + dt, top + r:top + r + dr, c:c + 1] for v in win])
        return win

    def _convolve(win, ws, out, add, ko, boxes):
        """The boxes share every stationary load: a tap's weight stays in the tensor engine while the input of all boxes streams
        past it."""
        accs = [nl.ndarray((P, dt, dr, dc), dtype=f32, buffer=nl.psum) for _, dt, _, dr, _, dc in boxes]
        first = True
        with nl.no_reorder():
            for kt in range(K):
                for ky in range(K):
                    for kx in range(K):
                        for ki in range(ni):
                            for acc, (t, dt, r, dr, c, dc) in zip(accs, boxes):
                                nisa.nc_matmul(dst=acc, stationary=ws[ki][ko][:, kt, ky, kx, :],
                                               moving=win[ki][:, t + kt:t + kt + dt, r + ky:r + ky + dr, c + kx:c + kx + dc],
                                               accumulate=not first)
                            first = False
        for acc, (t, dt, r, dr, c, dc) in zip(accs, boxes):
            to = out[:, t:t + dt, r:r + dr, c:c + dc]
            if add is None:
                nisa.tensor_scalar(dst=to, data=acc, op0=nl.add, operand0=bias[:, ko:ko + 1])
            else:
                for i in range(dt):  # this instruction takes two free dimensions at most
                    nisa.scalar_tensor_tensor(dst=to[:, i], data=acc[:, i], op0=nl.add, operand0=bias[:, ko:ko + 1], op1=nl.add,
                                              operand1=add[:, t + i, r:r + dr, c:c + dc])

    nk = max(1, min(no, W_BYTES // (2 * K ** 3 * ni * P)))  # output channel tiles per turn
    dt, dr = _plan(max(1, half))
    for k0 in range(0, no, nk):
        kos = range(k0, min(no, k0 + nk))
        ws = [{} for _ in range(ni)]
        for ki in range(ni):
            for ko in kos:
                ws[ki][ko] = nl.ndarray((P, K, K, K, P), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=ws[ki][ko], src=w[ki * P:(ki + 1) * P, :, :, :, ko * P:(ko + 1) * P])
        for r0 in range(lo, hi, dr):
            nr = min(dr, hi - r0)
            for t0 in range(0, T, dt):
                nt = min(dt, T - t0)
                win = _window(t0, nt, r0, nr)
                if k0 == 0 and t0 + nt == T:
                    for ki in range(ni):
                        nisa.dma_copy(dst=kept[ki * P:(ki + 1) * P, :, r0:r0 + nr, :], src=win[ki][:, nt:nt + K - 1, 1:nr + 1, 1:W + 1])
                boxes = _boxes(nt, nr, W)
                for ko in kos:
                    q = slice(ko * P, (ko + 1) * P)
                    out, add = nl.ndarray((P, nt, nr, W), dtype=bf16, buffer=nl.sbuf), None
                    if res is not None:
                        add = nl.ndarray((P, nt, nr, W), dtype=bf16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=add, src=res[q, t0:t0 + nt, r0:r0 + nr, :])
                    for i in range(0, len(boxes), BANKS):
                        _convolve(win, ws, out, add, ko, boxes[i:i + BANKS])
                    nisa.dma_copy(dst=y[q, t0:t0 + nt, r0:r0 + nr, :], src=out)
                    for s in range(2):
                        e = nl.ndarray((P, nt, nr, 1), dtype=bf16, buffer=nl.sbuf)
                        c = (1 - s) * (W - 1)
                        nisa.tensor_copy(dst=e, src=out[:, :, :, c:c + 1])
                        nisa.dma_copy(dst=edges[s, q, t0:t0 + nt, r0:r0 + nr], src=e[:, :, :, 0])
    return y, edges, kept


def make_kernel():
    """The callable torch code uses. Build it before dynamo traces: defining an nki.jit kernel while tracing fails."""
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    return wrap_nki(nki.jit(nsconv3d))[2]


def sample(cin: int, cout: int, t: int, h: int, w: int, edge: bool = False, res: bool = False):
    """Fixed inputs of the kernel, in its order, and the FP32 results of the operations it replaces. ``edge``: no neighbours."""
    import torch
    import torch.nn.functional as F

    g = torch.Generator().manual_seed(0)
    rand = lambda *s: torch.randn(*s, generator=g).bfloat16()
    x, cache = 3 * rand(cin, t, h, w + 2), F.silu(rand(cin, 2, h, w + 2))
    if edge:
        for v in (x, cache):
            v[..., 0] = v[..., -1] = 0
    gamma = (cin**0.5 * (1 + 0.3 * torch.randn(cin, 1, generator=g))).float()
    wt = (torch.randn(cout, cin, 3, 3, 3, generator=g) / (cin * 27) ** 0.5).bfloat16()
    b = torch.randn(cout, 1, generator=g)
    sides = lambda v: torch.stack((v[..., 0], v[..., -1])).contiguous()
    args = [x[..., 1:-1].contiguous(), sides(x), cache[..., 1:-1].contiguous(), sides(cache), gamma, pack_weight(wt), b]
    act = torch.cat((cache.float(), F.silu(F.normalize(x.float(), dim=0) * gamma[:, :, None, None])), 1)
    y = F.conv3d(F.pad(act, (0, 0, 1, 1))[None], wt.float(), b[:, 0])[0]
    if res:
        args.append(rand(cout, t, h, w))
        y = y + args[-1].float()
    return args, (y, sides(y).flip(0), act[:, -2:, :, 1:-1])


def self_test(kernel, comp, dev, cin: int, cout: int, t: int, h: int, w: int, limit: float = 3e-3, edge: bool = False,
              res: bool = False) -> float:
    """One launch on fixed inputs against the FP32 reference on the host. Raises on a mismatch, NaN included."""
    args, want = sample(cin, cout, t, h, w, edge, res)
    got = comp(lambda *a: kernel(*a))(*[a.to(dev) for a in args])
    errs = []
    for name, y, ref in zip(("output", "edges", "cache"), got, want):
        d, e = y.cpu().float() - ref, ref.pow(2).mean()
        errs.append(float((d.pow(2).mean() / e).sqrt()))
        worst = float((d.pow(2).flatten(0, -3).mean(0).max() / e).sqrt())  # of one position in the last two dimensions: a seam
        if not (errs[-1] < limit and worst < 4 * limit):
            raise RuntimeError(f"NKI norm + SiLU + conv {cin}->{cout} {t}x{h}x{w} self-test failed: {name} has relative error "
                               f"{errs[-1]:.3e}, at the worst position {worst:.3e} (limit {limit})")
    return max(errs)
