"""Wan2.2 VAE decoder on one chip, from the unmodified diffusers modules.

``AutoencoderKLWan`` decodes one latent frame at a time and keeps the last two input frames of every causal convolution in a
Python list. Here each stage of the decoder (input + middle block, every up block, output) is one pure function

    stage(x, *caches) -> (x, *new caches)

so that it compiles to a static graph and the caches stay on the device. A stage has at most three variants, by the state of
its caches: frame 0 (none), frame 1 (the temporal upsamplers hold the marker "Rep") and every later frame. The up blocks are
separate graphs to keep each compile small.

With several ranks the frame is split by width: the first stage (global attention, 1% of the work) runs whole on every rank,
then each rank keeps its own latent columns. Only convolutions with a kernel wider than one column look across a seam; each
trades one column with both neighbours first (``SpatialConv``). The output stage gathers the strips. All ranks run the same
graphs: a rank's place is data (``Strips``), not code. A width that the ranks do not divide is decoded whole by rank 0.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

REP = "Rep"  # diffusers' marker: a temporal upsampler that has seen frame 0 only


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


def _rewrite(module, strips: Strips) -> None:
    for name, m in module.named_children():
        if type(m).__name__ == "WanUpsample":
            assert tuple(float(s) for s in m.scale_factor) == (2.0, 2.0) and m.mode == "nearest-exact", (m.scale_factor, m.mode)
            setattr(module, name, _Repeat2x())
        elif type(m).__name__ == "WanRMS_norm":
            setattr(module, name, _RMSNorm(m))
        elif isinstance(m, (torch.nn.Conv2d, torch.nn.Conv3d)):
            if m.kernel_size[-1] > 1:
                setattr(module, name, SpatialConv(m, strips))
        else:
            _rewrite(m, strips)


class WanDecoder:
    """Decodes like ``vae.decode`` (no tiling, no slicing). ``compile_fn``: compiles a stage function (None: eager).
    With ``world`` > 1 every rank calls ``decode`` with the same z and rank 0 gets the clip, the others None."""

    def __init__(self, vae, device=None, compile_fn=None, dtype=None, rank: int = 0, world: int = 1):
        self.cfg = vae.config
        self.dev = device or torch.device("cpu")
        self.dtype = dtype or vae.dtype
        vae = vae.to(self.dtype)
        dec = vae.decoder
        self.strips = Strips(rank, world, self.dtype)
        _rewrite(dec, self.strips)
        self.strips.to(self.dev)
        self.post_quant = vae.post_quant_conv.to(self.dev)
        dec.to(self.dev)
        self.compile_fn = compile_fn or (lambda f: f)
        if compile_fn is not None:  # one code object serves every stage and cache state: dynamo's default limit is 8 graphs
            import torch._dynamo.config as dc

            dc.cache_size_limit, dc.recompile_limit, dc.accumulated_recompile_limit = 1024, 1024, 1 << 20
        self.stages = [self._head_in(dec)] + [self._up(b) for b in dec.up_blocks] + [self._head_out(dec)]
        self.take = self.compile_fn(lambda x: self.strips.take(x))
        self.graphs: dict = {}  # (stage, split, cache pattern, first, input shape) -> [cache pattern after it, compiled function]

    # ------------------------------------------------------------------ stages: f(x, caches, idx, first) on diffusers modules
    def _head_in(self, dec):
        def f(x, cache, idx, first):
            x = _cached_conv(dec.conv_in, self.post_quant(x), cache, idx)
            return dec.mid_block(x, feat_cache=cache, feat_idx=idx)
        return f

    @staticmethod
    def _up(block):
        return lambda x, cache, idx, first: block(x, feat_cache=cache, feat_idx=idx, first_chunk=first)

    def _head_out(self, dec):
        def f(x, cache, idx, first):
            y = _cached_conv(dec.conv_out, dec.nonlinearity(dec.norm_out(x)), cache, idx)
            return self.strips.gather(y[None]) if self.strips.on else y  # split: [world, ...], one strip per rank
        return f

    def _run(self, i: int, x, state: list, first: bool, split: bool = False):
        """Stage ``i`` on x with its cache list ``state`` (None / REP / tensor entries, grown on frame 0). ``split``: x is this
        rank's strip."""
        self.strips.on = split
        pattern = tuple("t" if torch.is_tensor(c) else c for c in state)
        key = (i, split, pattern, first, tuple(x.shape))
        if key not in self.graphs:
            self.graphs[key] = [None, self.compile_fn(self._pure(i, pattern, first))]
        meta, g = self.graphs[key]
        self._last_pattern = None  # set when the first call traces g
        out = g(x, *[c for c in state if torch.is_tensor(c)])
        if meta is None:
            meta = self.graphs[key][0] = self._last_pattern
        assert meta is not None and len(out) - 1 == sum(m == "t" for m in meta), (key, meta, len(out))
        it = iter(out[1:])
        return out[0], [next(it) if m == "t" else m for m in meta]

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
        state: list = [[] for _ in self.stages]
        frames = z.shape[2]
        upload = lambda t: z[:, :, t:t + 1].contiguous().to(self.dtype).to(self.dev)
        clip, done = None, None  # done: the last frame copied to the host, not yet in the clip
        nxt = upload(0)
        for t in range(frames):
            x = nxt
            for i in range(len(self.stages)):
                if split and i == 1:
                    x = self.take(x)
                x, state[i] = self._run(i, x, state[i], t == 0, split and i > 0)
            # Frame t runs on the device: meanwhile the host finishes frame t - 1 and uploads frame t + 1.
            if done is not None:
                clip = self._store(clip, done, t - 1, frames)
            if t + 1 < frames:
                nxt = upload(t + 1)
            if s.rank:
                x.reshape(-1)[:1].cpu()  # the runtime queues about 63 launches: wait for this frame, as rank 0's copy does
            else:
                done = x.cpu()
        return None if s.rank else self._store(clip, done, frames - 1, frames)

    def _store(self, clip, y, t: int, frames: int):
        """The output stage's y for latent frame ``t`` (strips stacked in dim 0 when split) -> its place in the clip, which
        frame 0 allocates: a new one per call, the caller keeps it."""
        if y.dim() == 6:
            y = torch.cat(y.unbind(0), -1)
        p = self.cfg.patch_size
        if p is not None:
            from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify

            y = unpatchify(y, patch_size=p)
        n = 2 ** sum(self.cfg.temperal_downsample)  # output frames per latent frame after the first, which gives one
        if clip is None:
            clip = torch.empty(*y.shape[:2], 1 + n * (frames - 1), *y.shape[3:], dtype=y.dtype)
        at = clip[:, :, 1 + n * (t - 1):1 + n * t] if t else clip[:, :, :1]
        assert at.shape == y.shape, (at.shape, y.shape)
        torch.clamp(y, -1.0, 1.0, out=at)
        return clip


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
    return WanDecoder(vae, torch.device("neuron:0"), lambda f: torch.compile(f, backend=backend, fullgraph=True, dynamic=False),
                      rank=rank, world=world)
