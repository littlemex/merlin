"""Run diffusers' ``Cosmos3OmniPipeline`` with our backbone in place of ``Cosmos3OmniTransformer``.

The pipeline keeps the host stages (prompt templates + tokenizer, joint-sequence packing, mRoPE ids, CFG,
UniPC, Wan2.2 VAE decode, audio decode); every transformer call goes to ``model.reference.Cosmos3Omni``, whose
backbone is the CPU reference or the TP=4 Neuron engine, with the prompt's und K/V cached across steps.
"""

from __future__ import annotations

import contextlib
import time

import torch

# diffusers is a host-pipeline dependency of this module only (the reference / engine do not need it).


def _model_mixin():
    from diffusers.models.modeling_utils import ModelMixin

    return ModelMixin


class TransformerShim(_model_mixin()):
    """Duck-types the parts of ``Cosmos3OmniTransformer`` the pipeline touches (config, dtype, device,
    cache_context, action_dim, __call__) without holding its 31 GB of weights."""

    def __init__(self, omni, model_path: str):
        super().__init__()
        from diffusers import Cosmos3OmniTransformer
        from diffusers.configuration_utils import FrozenDict

        cfg = dict(Cosmos3OmniTransformer.load_config(model_path, subfolder="transformer"))
        cfg.setdefault("rope_axes_dim", (cfg.get("rope_scaling") or {}).get("mrope_section", [24, 20, 20]))
        self._internal_dict = FrozenDict(cfg)
        self.omni = omni
        self.action_dim = cfg.get("action_dim")
        self._anchor = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16), requires_grad=False)
        self.calls: list[float] = []

    @property
    def config(self):
        return self._internal_dict

    @property
    def dtype(self):
        return torch.bfloat16

    def cache_context(self, *a, **k):
        return contextlib.nullcontext()

    def forward(self, **kw):
        t = time.perf_counter()
        out = self.omni(**kw)
        self.calls.append(time.perf_counter() - t)
        return out


def skip_blank_encode(pipe) -> None:
    """Do not VAE-encode the blank clip of a request without visual conditioning.

    ``prepare_latents`` always encodes a clip. Without an image, a video or an action that clip is all zeros, its latents
    are multiplied by a condition mask that is zero everywhere, and only their shape matters: they are replaced by zeros of
    that shape. A conditioned request, a black image included, is encoded as before."""
    prepare, encode = pipe.prepare_latents, pipe._encode_video
    state = {"blank": False}

    def prepare_latents(*a, **kw):
        assert not a, "the pipeline passes keywords only"
        state["blank"] = all(kw.get(k) is None for k in ("image", "video", "action"))
        try:
            return prepare(**kw)
        finally:
            state["blank"] = False

    def _encode_video(x):
        if not state["blank"]:
            return encode(x)
        c = pipe.vae.config
        b, _, t, h, w = x.shape
        st, ss = c.scale_factor_temporal, c.scale_factor_spatial
        if (t - 1) % st or h % ss or w % ss:
            return encode(x)  # a size whose latent shape this does not predict
        return torch.zeros((b, c.z_dim, (t - 1) // st + 1, h // ss, w // ss), dtype=x.dtype, device=x.device)

    pipe.prepare_latents, pipe._encode_video = prepare_latents, _encode_video


def decode_on_device(pipe, driver) -> None:
    """Send the pipeline's VAE decode to the engine's decoder. Encoding (conditioned requests) stays on the host."""
    from types import SimpleNamespace

    def decode(z, return_dict: bool = True):
        y = driver.call("vae_decode", z.to(torch.bfloat16).contiguous())
        return SimpleNamespace(sample=y) if return_dict else (y,)

    pipe.vae.decode = decode


def build_pipeline(model_path: str, omni):
    from diffusers import Cosmos3OmniPipeline

    shim = TransformerShim(omni, model_path)
    pipe = Cosmos3OmniPipeline.from_pretrained(model_path, transformer=shim, torch_dtype=torch.bfloat16,
                                               enable_safety_checker=False)
    skip_blank_encode(pipe)
    return pipe, shim
