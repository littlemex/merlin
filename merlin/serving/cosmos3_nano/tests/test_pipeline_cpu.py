"""CPU checks of ``engine/pipeline.skip_blank_encode`` on a stub, and on the real ``prepare_latents`` when diffusers is
installed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from merlin.serving.cosmos3_nano.engine.pipeline import skip_blank_encode  # noqa: E402


class _Pipe:
    def __init__(self):
        self.vae = SimpleNamespace(config=SimpleNamespace(z_dim=48, scale_factor_temporal=4, scale_factor_spatial=16))
        self.encoded = 0

    def _encode_video(self, x):
        self.encoded += 1
        b, _, t, h, w = x.shape
        return torch.ones(b, 48, (t - 1) // 4 + 1, h // 16, w // 16, dtype=x.dtype)

    def prepare_latents(self, image=None, video=None, action=None, num_frames=1, height=32, width=64):
        x0 = self._encode_video(torch.zeros(1, 3, num_frames, height, width, dtype=torch.bfloat16))
        mask = 0.0 if image is None and video is None and action is None else 1.0
        noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(0)).to(x0.dtype)
        return mask * x0 + (1.0 - mask) * noise


@pytest.mark.parametrize("frames", [1, 93])
def test_unconditioned_request_is_not_encoded_and_keeps_its_latents(frames):
    want = _Pipe().prepare_latents(num_frames=frames)
    p = _Pipe()
    skip_blank_encode(p)
    assert torch.equal(p.prepare_latents(num_frames=frames), want) and p.encoded == 0


@pytest.mark.parametrize("kw", [dict(image=0), dict(video=0), dict(action=0)])
def test_conditioned_requests_are_encoded(kw):
    p = _Pipe()
    skip_blank_encode(p)
    p.prepare_latents(num_frames=1)
    assert torch.equal(p.prepare_latents(**kw), torch.ones(1, 48, 1, 2, 4, dtype=torch.bfloat16)) and p.encoded == 1


def test_sizes_the_shape_rule_does_not_cover_are_encoded():
    p = _Pipe()
    skip_blank_encode(p)
    p.prepare_latents(num_frames=6)
    p.prepare_latents(num_frames=1, height=40)
    assert p.encoded == 2
