"""Wan2.2 VAE decoder on one chip, from the unmodified diffusers modules.

``AutoencoderKLWan`` decodes one latent frame at a time and keeps the last two input frames of every causal convolution in a
Python list. Here each stage of the decoder (input + middle block, every up block, output) is one pure function

    stage(x, *caches) -> (x, *new caches)

so that it compiles to a static graph and the caches stay on the device. A stage has at most three variants, by the state of
its caches: frame 0 (none), frame 1 (the temporal upsamplers hold the marker "Rep") and every later frame. The up blocks are
separate graphs to keep each compile small. A split decode runs its later frames two per launch (``later``): a convolution
reads two cached frames beside its new ones, so a longer launch repeats less input and trades columns less often.

With several ranks the frame is split by width: each rank decodes its own latent columns. Convolutions with a kernel wider than
one column look across a seam; each trades one column with both neighbours first (``SpatialConv``, and ``_UpConv`` for the one
after a nearest 2x upsample). The middle block's attention is global: every rank computes it on the whole frame
(``_WholeWidth``). The output stage gathers the strips. All ranks run the same
graphs: a rank's place is data (``Strips``), not code. A width that the ranks do not divide is decoded whole by rank 0.
"""

from __future__ import annotations

import contextlib
import os

import torch
import torch.nn.functional as F

REP = "Rep"  # diffusers' marker: a temporal upsampler that has seen frame 0 only
# Extra neuronx-cc arguments for later graphs of a split decode, by stage and strip (frames, height, width): only graphs whose
# results were compared with the default's on the device; every other graph keeps the backend's "--model-type transformer -O2"
# (the last value of an option wins). At -O3 up3 takes 8.5 ms less per launch, up2 4 and up1 0.6. NEVER for a graph that holds the
# NKI kernel: at -O3 the fused up3 returned a wrong output (off by 640 to 2600 times its norm, finite) without any error.
CC_ARGS = {(2, (4, 60, 26)): ["-O3"], (3, (8, 120, 52)): ["-O3"], (4, (8, 240, 104)): ["-O3"]}
# Opt-in: up3's residual blocks as the NKI kernel of vae_nsconv_nki.py. Faster, but changes around it that should be harmless
# (-O3, another selection of the halo) corrupted that stage's output, and the kernel's own test does not see it.
VAE_NKI = os.environ.get("COSMOS3_VAE_NKI", "0") == "1"


class _Repeat2x(torch.nn.Module):
    """Nearest 2x upsampling of [N, C, H, W]: what WanUpsample ("nearest-exact", scale 2) computes, without interpolate."""

    def forward(self, x):
        n, c, h, w = x.shape
        return x[:, :, :, None, :, None].expand(n, c, h, 2, w, 2).reshape(n, c, 2 * h, 2 * w)


class _RMSNorm(torch.nn.Module):
    """diffusers' WanRMS_norm (channels first, no bias). In BF16 it normalizes in FP32, as diffusers does, but multiplies by the
    reciprocal root of the sum of squares: the compiler lowers ``F.normalize`` (a p-norm, an expand and a division) to
    something 4 to 30 times slower on the device, which was most of what the up blocks spent outside their convolutions."""

    def __init__(self, norm):
        super().__init__()
        assert norm.channel_first and not torch.is_tensor(norm.bias), norm
        self.norm = norm

    def forward(self, x):
        if x.dtype not in (torch.bfloat16, torch.float16):
            return self.norm(x)
        y = x.float()
        y = y * (y * y).sum(1, keepdim=True).clamp_min(1e-24).rsqrt()  # F.normalize's eps, 1e-12, squared
        return y.to(x.dtype) * self.norm.scale * self.norm.gamma


class Strips(torch.nn.Module):
    """This rank's strip of the width. ``on``: the stage that runs now works on strips. The selections are one-hot buffers,
    so that every rank compiles the same graph."""

    def __init__(self, rank: int, world: int, dtype):
        super().__init__()
        self.rank, self.world, self.on = rank, world, False
        mine, near = torch.zeros(world, dtype=dtype), torch.zeros(2, 2 * world, dtype=dtype)
        mine[rank] = 1
        if rank > 0:
            near[0, 2 * (rank - 1)] = 1  # the left neighbour's last column
        if rank < world - 1:
            near[1, 2 * (rank + 1) + 1] = 1  # the right neighbour's first column
        self.register_buffer("mine", mine)
        self.register_buffer("near", near)

    def gather(self, x):
        """[n, ...] on every rank -> [world * n, ...], in rank order."""
        import torch.distributed as dist
        import torch.distributed._functional_collectives as fc

        return fc.all_gather_tensor(x.contiguous(), 0, dist.group.WORLD)

    def take(self, x):
        """The whole width -> this rank's strip."""
        y = x.reshape(*x.shape[:-1], self.world, x.shape[-1] // self.world)
        return (y * self.mine[:, None]).sum(-2)

    def widen(self, x):
        """One column of each neighbour on either side; zeros, the convolution's own padding, at the frame's edges. Both
        columns travel in one collective and are used before the next one (TRN2_PITFALLS #1)."""
        g = self.gather(torch.stack((x[..., -1], x[..., 0])))
        left, right = (self.near @ g.flatten(1)).reshape(2, *x.shape[:-1], 1).unbind(0)
        return torch.cat((left, x, right), -1)


class SpatialConv(torch.nn.Module):
    """Every convolution of the decoder that is wider than one column: diffusers' WanCausalConv3d (with its cache argument) or
    Conv2d. The one place to change how such a convolution is computed."""

    def __init__(self, conv, strips: Strips):
        super().__init__()
        assert conv.kernel_size[-1] == 3 and set(conv.stride) == {1}, conv
        self.conv, self.strips = conv, strips

    def forward(self, x, cache_x=None):
        c = self.conv
        if not self.strips.on:
            return c(x) if cache_x is None else c(x, cache_x)
        if x.dim() == 4:
            return F.conv2d(self.strips.widen(x), c.weight, c.bias, padding=(c.padding[0], 0))
        if cache_x is None and x.shape[2] == 1:  # one frame after zeros: only the kernel's last slice in time counts. As a
            # Conv3d the compiler refuses this at 480p (NCC_EXTP003, 1.9 M instructions)
            y = F.conv2d(self.strips.widen(x[:, :, 0]), c.weight[:, :, -1], c.bias, padding=(c._padding[2], 0))
            return y[:, :, None]
        before = c._padding[4]  # causal: all padding in time comes first
        if cache_x is not None:
            x, before = torch.cat([cache_x, x], 2), before - cache_x.shape[2]
        x = F.pad(self.strips.widen(x), (0, 0, c._padding[2], c._padding[3], before, 0))
        return F.conv3d(x, c.weight, c.bias)


class _WholeWidth(torch.nn.Module):
    """A block that looks at the whole frame (attention, about 0.1% of the decoder's arithmetic): every rank gathers the strips,
    computes all of it and keeps its own strip."""

    def __init__(self, block, strips: Strips):
        super().__init__()
        self.block, self.strips = block, strips

    def forward(self, x):
        s = self.strips
        if not s.on:
            return self.block(x)
        return s.take(self.block(torch.cat(s.gather(x[None]).unbind(0), -1)))


class _UpConv(torch.nn.Module):
    """A nearest 2x upsample and the 3 x 3 convolution after it. On strips both are one 2 x 2 convolution of the small input:
    of three neighbouring taps two always read the same pixel, so (k0, k1 + k2) on pixels (i - 1, i) gives output 2 i and
    (k0 + k1, k2) on (i, i + 1) gives 2 i + 1. The same function with 4 products per output instead of 9."""

    def __init__(self, conv, strips: Strips):
        super().__init__()
        assert conv.kernel_size == (3, 3) and conv.padding == (1, 1) and conv.groups == 1, conv
        self.whole, self.strips = torch.nn.Sequential(_Repeat2x(), SpatialConv(conv, strips)), strips
        if strips.world > 1:
            fold = torch.tensor([[[1.0, 0, 0], [0, 1, 1]], [[1, 1, 0], [0, 0, 1]]])  # [phase, tap of 2, tap of 3]
            k = torch.einsum("aph,bqw,oihw->aboipq", fold, fold, conv.weight.detach().float())  # summed in FP32, cast once
            self.register_buffer("weight", k.flatten(0, 2).to(conv.weight.dtype).contiguous())  # [4 out, in, 2, 2]
            self.register_buffer("bias", None if conv.bias is None else conv.bias.detach().repeat(4))

    def forward(self, x):
        if not self.strips.on:
            return self.whole(x)
        n, _, h, w = x.shape
        y = F.conv2d(self.strips.widen(x), self.weight, self.bias, padding=(1, 0))  # [n, 4 out, h + 1, w + 1]
        y = y.chunk(4, 1)  # by (row, column) phase: phase 1 starts one pixel later
        rows = [torch.stack([y[2 * a + b][:, :, a:a + h, b:b + w] for b in (0, 1)], -1) for a in (0, 1)]
        return torch.stack(rows, 3).reshape(n, -1, 2 * h, 2 * w)


class _FusedBlock(torch.nn.Module):
    """A residual block on strips from frame 2 on, each norm + SiLU + convolution one call of ``vae_nsconv_nki.nsconv3d``. The
    compiler's form copies a block's input up to five times around each convolution (halo, cache, padding, layout, spills);
    the kernel reads and writes it once. Same results and caches as the block's own forward."""

    def __init__(self, block, strips: Strips, kernel):
        super().__init__()
        self.block, self.strips, self.kernel = block, strips, kernel
        for i, (norm, conv) in enumerate(((block.norm1, block.conv1), (block.norm2, block.conv2))):
            c = conv.conv
            self.register_buffer(f"w{i}", c.weight.detach().permute(1, 2, 3, 4, 0).contiguous())  # vae_nsconv_nki.pack_weight
            self.register_buffer(f"b{i}", c.bias.detach().float()[:, None])
            self.register_buffer(f"g{i}", norm.norm.scale * norm.norm.gamma.detach().float().reshape(-1, 1))

    def _conv(self, i: int, x, edges, old, *res):
        """``edges``: x's last and first column. They travel with the cache's in one collective (TRN2_PITFALLS #1)."""
        mine = torch.cat((torch.stack((old[..., -1], old[..., 0])), edges), 2)
        near = (self.strips.near @ self.strips.gather(mine).flatten(1)).reshape(mine.shape)
        k = old.shape[1]
        return self.kernel(x, near[:, :, k:].contiguous(), old, near[:, :, :k].contiguous(), getattr(self, f"g{i}"), getattr(self, f"w{i}"),
                           getattr(self, f"b{i}"), *res)

    def forward(self, x, edges, cache, idx):
        """x [1, C, T, H, W] and its edges (None: taken from x) -> the block's output and that one's edges."""
        i = idx[0]
        res = x if isinstance(self.block.conv_shortcut, torch.nn.Identity) else self.block.conv_shortcut(x)
        if edges is None:
            edges = torch.stack((x[0, ..., -1], x[0, ..., 0]))
        y, edges, new = self._conv(0, x[0], edges, cache[i][0])
        cache[i] = new[None]
        y, edges, new = self._conv(1, y, edges, cache[i + 1][0], res[0])
        cache[i + 1] = new[None]
        idx[0] += 2
        return y[None], edges


def _rewrite(module, strips: Strips) -> None:
    for name, m in module.named_children():
        if isinstance(m, torch.nn.Sequential) and type(m[0]).__name__ == "WanUpsample":
            up, conv = m
            assert tuple(float(s) for s in up.scale_factor) == (2.0, 2.0) and up.mode == "nearest-exact", (up.scale_factor, up.mode)
            setattr(module, name, _UpConv(conv, strips))
        elif type(m).__name__ == "WanRMS_norm":
            setattr(module, name, _RMSNorm(m))
        elif isinstance(m, (torch.nn.Conv2d, torch.nn.Conv3d)):
            if m.kernel_size[-1] > 1:
                setattr(module, name, SpatialConv(m, strips))
        elif type(m).__name__ == "WanAttentionBlock":
            _rewrite(m, strips)
            setattr(module, name, _WholeWidth(m, strips))
        else:
            _rewrite(m, strips)


class WanDecoder:
    """Decodes like ``vae.decode`` (no tiling, no slicing). ``compile_fn``: compiles a stage function (None: eager).
    With ``world`` > 1 every rank calls ``decode`` with the same z and rank 0 gets the clip, the others None.
    ``kernel``: ``vae_nsconv_nki``'s, for the residual blocks of the up blocks whose strips have a shape in ``fused``."""

    fused = {(8, 240, 104)}  # (frames, height, width): up3 at 480 x 832 on four ranks, two latent frames

    def __init__(self, vae, device=None, compile_fn=None, dtype=None, rank: int = 0, world: int = 1, kernel=None):
        self.cfg = vae.config
        self.dev = device or torch.device("cpu")
        self.dtype = dtype or vae.dtype
        vae = vae.to(self.dtype)
        dec = vae.decoder
        self.strips = Strips(rank, world, self.dtype)
        _rewrite(dec, self.strips)
        self.fused_blocks = torch.nn.ModuleList()
        self.kernel_stages = range(1, 1 + len(dec.up_blocks)) if kernel is not None and world > 1 else ()
        self.stages = [self._head_in(dec)] + [self._up(b, kernel if world > 1 else None) for b in dec.up_blocks] + [self._head_out(dec)]
        self.fused_blocks.to(self.dev)
        self.strips.to(self.dev)
        self.post_quant = vae.post_quant_conv.to(self.dev)
        dec.to(self.dev)
        self.compile_fn, self.compiled = compile_fn or (lambda f: f), compile_fn is not None
        if compile_fn is not None:  # one code object serves every stage and cache state: dynamo's default limit is 8 graphs
            import torch._dynamo.config as dc

            dc.cache_size_limit, dc.recompile_limit, dc.accumulated_recompile_limit = 1024, 1024, 1 << 20
        self.later = 2 if world > 1 else 1  # latent frames per launch from frame 2 on, where every cache is a tensor
        self.graphs: dict = {}  # (stage, split, cache pattern, first, input shape) -> [cache pattern after it, compiled function]

    # ------------------------------------------------------------------ stages: f(x, caches, idx, first) on diffusers modules
    def _head_in(self, dec):
        def f(x, cache, idx, first):
            x = _cached_conv(dec.conv_in, self.post_quant(x), cache, idx)
            return dec.mid_block(x, feat_cache=cache, feat_idx=idx)
        return f

    def _up(self, block, kernel):
        plain = lambda x, cache, idx, first: block(x, feat_cache=cache, feat_idx=idx, first_chunk=first)
        if kernel is None:
            return plain
        blocks = [_FusedBlock(b, self.strips, kernel) for b in block.resnets]
        self.fused_blocks.extend(blocks)

        def f(x, cache, idx, first):
            if not self._fits(x, self.fused):
                return plain(x, cache, idx, first)
            y, edges = x, None  # from here on the block's own forward
            for b in blocks:
                y, edges = b(y, edges, cache, idx)
            if block.upsampler is not None:
                y = block.upsampler(y, feat_cache=cache, feat_idx=idx)
            return y if block.avg_shortcut is None else y + block.avg_shortcut(x, first_chunk=first)
        return f

    def _fits(self, x, shapes) -> bool:
        """Whether the kernel can run on x: a strip of a tested shape, and the stage's caches are full."""
        return self.full and self.strips.on and x.shape[0] == 1 and tuple(x.shape[2:]) in shapes

    def _head_out(self, dec):
        def f(x, cache, idx, first):
            y = _cached_conv(dec.conv_out, dec.nonlinearity(dec.norm_out(x)), cache, idx)
            return self.strips.gather(y[None]) if self.strips.on else y  # split: [world, ...], one strip per rank
        return f

    def _run(self, i: int, x, state: list, first: bool, split: bool = False):
        """Stage ``i`` on x with its cache list ``state`` (None / REP / tensor entries, grown on frame 0). ``split``: x is this
        rank's strip."""
        self.strips.on = split
        # Two frames in every cache (frame 0 leaves one). Read here and not in the traced code: a look at a cache's shape there
        # changes the order of the graph's inputs, and with it the key of every compiled graph.
        self.full = bool(state) and all(torch.is_tensor(c) and c.shape[2] == 2 for c in state)
        pattern = tuple("t" if torch.is_tensor(c) else c for c in state)
        key = (i, split, pattern, first, tuple(x.shape))
        if key not in self.graphs:
            self.graphs[key] = [None, self.compile_fn(self._pure(i, pattern, first))]
        meta, g = self.graphs[key]
        self._last_pattern = None  # set when the first call traces g
        with _cc_args(self._args(i, x) if meta is None else None):  # read by the backend when the first call compiles g
            out = g(x, *[c for c in state if torch.is_tensor(c)])
        if meta is None:
            meta = self.graphs[key][0] = self._last_pattern
        assert meta is not None and len(out) - 1 == sum(m == "t" for m in meta), (key, meta, len(out))
        it = iter(out[1:])
        return out[0], [next(it) if m == "t" else m for m in meta]

    def _args(self, i: int, x):
        """The extra compiler arguments of stage ``i``'s graph for x, or None."""
        if not (self.compiled and self.strips.on and self.full) or (i in self.kernel_stages and self._fits(x, self.fused)):
            return None
        return CC_ARGS.get((i, tuple(x.shape[2:])))

    def _pure(self, i, pattern, first):
        def g(x, *tensors):
            it = iter(tensors)
            cache = [next(it) if p == "t" else p for p in pattern] + [None] * (0 if pattern else 64)
            idx = [0]
            y = self.stages[i](x, cache, idx, first)
            cache = cache[:idx[0]]
            self._last_pattern = tuple("t" if torch.is_tensor(c) else c for c in cache)
            return (y, *[c for c in cache if torch.is_tensor(c)])
        return g

    # ------------------------------------------------------------------ whole clip
    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z [B, z_dim, T, h, w] -> clip [B, 3, 1 + 4 (T - 1), 16 h, 16 w] in [-1, 1], on the host (None on ranks > 0)."""
        s = self.strips
        split = s.world > 1 and z.shape[-1] % s.world == 0
        if s.rank and not split:
            return None
        if split:
            z = z.chunk(s.world, -1)[s.rank]
        state: list = [[] for _ in self.stages]
        frames = z.shape[2]
        later = self.later if split or s.world == 1 else 1  # rank 0 alone in a group: whole-width graphs, keep them small
        cuts = [0]  # the first frame of every launch, and the end; frames that do not fill a launch go one by one
        while cuts[-1] < frames:
            cuts.append(cuts[-1] + (later if 2 <= cuts[-1] <= frames - later else 1))
        upload = lambda k: z[:, :, cuts[k]:cuts[k + 1]].contiguous().to(self.dtype).to(self.dev)
        clip, done = None, None  # done: the last launch's frames copied to the host, not yet in the clip
        nxt = upload(0)
        for k in range(len(cuts) - 1):
            x = nxt
            for i in range(len(self.stages)):
                x, state[i] = self._run(i, x, state[i], k == 0, split)
            # Launch k runs on the device: meanwhile the host finishes the frames of launch k - 1 and uploads those of k + 1.
            if done is not None:
                clip = self._store(clip, done, cuts[k - 1], cuts[k], frames)
            if k + 2 < len(cuts):
                nxt = upload(k + 1)
            if s.rank:
                x.reshape(-1)[:1].cpu()  # the runtime queues about 63 launches: wait for this one, as rank 0's copy does
            else:
                done = x.cpu()
        return None if s.rank else self._store(clip, done, cuts[-2], frames, frames)

    def _store(self, clip, y, t: int, end: int, frames: int):
        """The output stage's y for latent frames ``t`` to ``end`` - 1 (strips stacked in dim 0 when split) -> their place in the
        clip, which frame 0 allocates: a new one per call, the caller keeps it."""
        if y.dim() == 6:
            y = torch.cat(y.unbind(0), -1)
        p = self.cfg.patch_size
        if p is not None:
            from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify

            y = unpatchify(y, patch_size=p)
        n = 2 ** sum(self.cfg.temperal_downsample)  # output frames per latent frame after the first, which gives one
        if clip is None:
            clip = torch.empty(*y.shape[:2], 1 + n * (frames - 1), *y.shape[3:], dtype=y.dtype)
        at = clip[:, :, 1 + n * (t - 1):1 + n * (end - 1)] if t else clip[:, :, :1]
        assert at.shape == y.shape, (at.shape, y.shape)
        torch.clamp(y, -1.0, 1.0, out=at)
        return clip


def _cc_args(args):
    """The scope in which a graph compiles with extra neuronx-cc arguments (None: the backend's own)."""
    if args is None:
        return contextlib.nullcontext()
    from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

    return scoped_compiler_args(args)


def _cached_conv(conv, x, cache, idx):
    """A causal convolution with diffusers' cache rule: keep the last two input frames."""
    i = idx[0]
    keep = x[:, :, -2:].clone()
    if keep.shape[2] < 2 and cache[i] is not None:
        keep = torch.cat([cache[i][:, :, -1:], keep], 2)
    y = conv(x, cache[i])
    cache[i] = keep
    idx[0] += 1
    return y


def build_decoder(model: str, rank: int = 0, world: int = 1):
    """This rank's decoder for ``launch.spawn``: every rank calls ``decode(z)`` with the same z; rank 0 returns the clip, the
    others None."""
    import libtorch_neuronx_lite  # noqa: F401  registers the "neuron" device
    from diffusers import AutoencoderKLWan
    from libtorch_neuronx_lite.compile.native_backend import register

    vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.bfloat16).eval()
    backend = register()
    comp = lambda f: torch.compile(f, backend=backend, fullgraph=True, dynamic=False)
    kernel = _tested_kernel(vae, comp) if VAE_NKI and world > 1 else None
    return WanDecoder(vae, torch.device("neuron:0"), comp, rank=rank, world=world, kernel=kernel)


def _tested_kernel(vae, comp, dev="neuron:0", stall: int = 1800):
    """The fused kernel, after one comparison with the operations it replaces for every shape a 480p decode uses. A mismatch
    raises; without an end after ``stall`` seconds the process prints where it hangs and exits."""
    import faulthandler

    from merlin.serving.cosmos3_nano.neuron import vae_nsconv_nki as nki

    kernel = nki.make_kernel()
    faulthandler.dump_traceback_later(stall, exit=True)
    try:
        for t, h, w in sorted(WanDecoder.fused):
            block = next(b for i, b in enumerate(vae.decoder.up_blocks) if 30 * 2**i == h)
            for cin, cout, res in sorted({s for r in block.resnets for s in ((r.in_dim, r.out_dim, False), (r.out_dim, r.out_dim, True))}):
                nki.self_test(kernel, comp, torch.device(dev), cin, cout, t, h, w, res=res)
    finally:
        faulthandler.cancel_dump_traceback_later()
    return kernel
