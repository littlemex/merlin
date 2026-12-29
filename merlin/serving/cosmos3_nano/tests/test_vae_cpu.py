"""The staged Wan2.2 decoder (eager, CPU) against ``AutoencoderKLWan.decode`` on a tiny random model."""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from merlin.serving.cosmos3_nano.neuron.vae import WanDecoder  # noqa: E402


def _vae(residual: bool):
    torch.manual_seed(0)
    kw = dict(base_dim=8, z_dim=4, dim_mult=[1, 2, 2, 2], num_res_blocks=1, temperal_downsample=[False, True, True],
              latents_mean=[0.0] * 4, latents_std=[1.0] * 4)
    if residual:  # the Wan2.2 layout: residual up blocks, 2 x 2 output patches
        kw.update(decoder_base_dim=8, is_residual=True, in_channels=12, out_channels=12, patch_size=2, scale_factor_spatial=16)
    return diffusers.AutoencoderKLWan(**kw).eval()


@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("frames", [1, 2, 4])
def test_staged_decode_equals_diffusers(residual, frames):
    vae = _vae(residual)
    z = torch.randn(1, 4, frames, 4, 6)
    with torch.no_grad():
        want = vae.decode(z, return_dict=False)[0]
    d = WanDecoder(copy.deepcopy(vae))
    got = d.decode(z)
    assert got.shape == want.shape and torch.equal(got, want)
    assert torch.equal(d.decode(z), want)  # no state is left behind
    assert max(sum(k[0] == i for k in d.graphs) for i in range(len(d.stages))) <= 3


def test_two_sizes_in_one_process():
    vae = _vae(True)
    d = WanDecoder(copy.deepcopy(vae), compile_fn=lambda f: torch.compile(f, backend="eager", fullgraph=True, dynamic=False))
    for h, w in ((4, 6), (6, 4), (4, 6)):
        z = torch.randn(1, 4, 3, h, w)
        with torch.no_grad():
            want = vae.decode(z, return_dict=False)[0]
        assert torch.equal(d.decode(z), want)
