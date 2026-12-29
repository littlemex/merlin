"""Wan2.2 VAE decoder on one logical NeuronCore, from the unmodified diffusers modules.

``AutoencoderKLWan`` decodes one latent frame at a time and keeps the last two input frames of every causal convolution in a
Python list. Here each stage of the decoder (input + middle block, every up block, output) is one pure function

    stage(x, *caches) -> (x, *new caches)

so that it compiles to a static graph and the caches stay on the device. A stage has at most three variants, by the state of
its caches: frame 0 (none), frame 1 (the temporal upsamplers hold the marker "Rep") and every later frame. The up blocks are
separate graphs to keep each compile small.
"""

from __future__ import annotations

import torch

REP = "Rep"  # diffusers' marker: a temporal upsampler that has seen frame 0 only


class _Repeat2x(torch.nn.Module):
    """Nearest 2x upsampling of [N, C, H, W]: what WanUpsample ("nearest-exact", scale 2) computes, without interpolate."""

    def forward(self, x):
        n, c, h, w = x.shape
        return x[:, :, :, None, :, None].expand(n, c, h, 2, w, 2).reshape(n, c, 2 * h, 2 * w)


def _replace_upsample(module) -> None:
    for name, m in module.named_children():
        if type(m).__name__ == "WanUpsample":
            assert tuple(float(s) for s in m.scale_factor) == (2.0, 2.0) and m.mode == "nearest-exact", (m.scale_factor, m.mode)
            setattr(module, name, _Repeat2x())
        else:
            _replace_upsample(m)


class WanDecoder:
    """Decodes like ``vae.decode`` (no tiling, no slicing). ``compile_fn``: compiles a stage function (None: eager)."""

    def __init__(self, vae, device=None, compile_fn=None, dtype=None):
        self.cfg = vae.config
        self.dev = device or torch.device("cpu")
        self.dtype = dtype or vae.dtype
        vae = vae.to(self.dtype)
        dec = vae.decoder
        _replace_upsample(dec)
        self.post_quant = vae.post_quant_conv.to(self.dev)
        dec.to(self.dev)
        self.compile_fn = compile_fn or (lambda f: f)
        if compile_fn is not None:  # one code object serves every stage and cache state: dynamo's default limit is 8 graphs
            import torch._dynamo.config as dc

            dc.cache_size_limit, dc.recompile_limit, dc.accumulated_recompile_limit = 1024, 1024, 1 << 20
        self.stages = [self._head_in(dec)] + [self._up(b) for b in dec.up_blocks] + [self._head_out(dec)]
        self.graphs: dict = {}  # (stage, cache pattern, first, input shape) -> [cache pattern after it, compiled function]

    # ------------------------------------------------------------------ stages: f(x, caches, idx, first) on diffusers modules
    def _head_in(self, dec):
        def f(x, cache, idx, first):
            x = _cached_conv(dec.conv_in, self.post_quant(x), cache, idx)
            return dec.mid_block(x, feat_cache=cache, feat_idx=idx)
        return f

    @staticmethod
    def _up(block):
        return lambda x, cache, idx, first: block(x, feat_cache=cache, feat_idx=idx, first_chunk=first)

    @staticmethod
    def _head_out(dec):
        return lambda x, cache, idx, first: _cached_conv(dec.conv_out, dec.nonlinearity(dec.norm_out(x)), cache, idx)

    def _run(self, i: int, x, state: list, first: bool):
        """Stage ``i`` on x with its cache list ``state`` (None / REP / tensor entries, grown on frame 0)."""
        pattern = tuple("t" if torch.is_tensor(c) else c for c in state)
        key = (i, pattern, first, tuple(x.shape))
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
        """z [B, z_dim, T, h, w] -> clip [B, 3, 1 + 4 (T - 1), 16 h, 16 w] in [-1, 1], on the host."""
        state: list = [[] for _ in self.stages]
        out = []
        for t in range(z.shape[2]):
            x = z[:, :, t:t + 1].to(self.dtype).to(self.dev)
            for i in range(len(self.stages)):
                x, state[i] = self._run(i, x, state[i], t == 0)
            out.append(x.cpu())
        y = torch.cat(out, 2)
        p = self.cfg.patch_size
        if p is not None:
            from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify

            y = unpatchify(y, patch_size=p)
        return y.clamp(-1.0, 1.0)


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
    """This rank's decoder for ``launch.spawn``: every rank calls ``decode(z)`` with the same z; rank 0 returns the clip,
    the others may return None. Today rank 0 decodes alone on its logical core."""
    if rank != 0:
        return _Idle()
    import libtorch_neuronx_lite  # noqa: F401  registers the "neuron" device
    from diffusers import AutoencoderKLWan
    from libtorch_neuronx_lite.compile.native_backend import register

    vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.bfloat16).eval()
    backend = register()
    return WanDecoder(vae, torch.device("neuron:0"),
                      lambda f: torch.compile(f, backend=backend, fullgraph=True, dynamic=False))


class _Idle:
    def decode(self, z):
        return None
