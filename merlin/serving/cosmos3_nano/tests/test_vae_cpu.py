"""The staged Wan2.2 decoder (eager, CPU) against ``AutoencoderKLWan.decode`` on a tiny random model."""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from merlin.serving.cosmos3_nano.neuron.vae import WanDecoder, _RMSNorm  # noqa: E402


def _vae(residual: bool):
    torch.manual_seed(0)
    kw = dict(base_dim=8, z_dim=4, dim_mult=[1, 2, 2, 2], num_res_blocks=1, temperal_downsample=[False, True, True],
              latents_mean=[0.0] * 4, latents_std=[1.0] * 4)
    if residual:  # the Wan2.2 layout: residual up blocks, 2 x 2 output patches
        kw.update(decoder_base_dim=8, is_residual=True, in_channels=12, out_channels=12, patch_size=2, scale_factor_spatial=16)
    return diffusers.AutoencoderKLWan(**kw).eval()


@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("frames", [1, 2, 3, 4])
def test_staged_decode_equals_diffusers(residual, frames):
    vae = _vae(residual)
    z = torch.randn(1, 4, frames, 4, 6)
    with torch.no_grad():
        want = vae.decode(z, return_dict=False)[0]
    d = WanDecoder(copy.deepcopy(vae))
    got = d.decode(z)
    assert got.shape == want.shape and torch.equal(got, want)
    kept = got.clone()
    assert torch.equal(d.decode(z), want)  # no state is left behind
    d.decode(-z)
    assert torch.equal(got, kept)  # a later decode does not write into a clip the caller holds
    assert max(sum(k[0] == i for k in d.graphs) for i in range(len(d.stages))) <= 3


@pytest.mark.parametrize("scale", [1.0, 1e-3, 100.0, 0.0])
def test_bf16_norm_equals_diffusers(scale):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanRMS_norm

    torch.manual_seed(0)
    for images, shape in ((False, (1, 256, 4, 6, 8)), (True, (4, 256, 6, 8))):
        norm = WanRMS_norm(256, images=images).to(torch.bfloat16)
        torch.nn.init.normal_(norm.gamma)
        x = (scale * torch.randn(shape)).to(torch.bfloat16)
        got, want = _RMSNorm(norm)(x), norm(x)
        assert got.dtype == want.dtype and (got != want).float().mean() < 1e-3  # FP32 rounding before the cast to BF16
        torch.testing.assert_close(got, want, rtol=2**-6, atol=0)


def test_two_sizes_in_one_process():
    vae = _vae(True)
    d = WanDecoder(copy.deepcopy(vae), compile_fn=lambda f: torch.compile(f, backend="eager", fullgraph=True, dynamic=False))
    for h, w in ((4, 6), (6, 4), (4, 6)):
        z = torch.randn(1, 4, 3, h, w)
        with torch.no_grad():
            want = vae.decode(z, return_dict=False)[0]
        assert torch.equal(d.decode(z), want)


def _split_rank(rank, world, init, out):
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init}", rank=rank, world_size=world)
    try:
        res, d = {}, WanDecoder(_vae(True), rank=rank, world=world)
        for frames, w in ((1, 8), (2, 8), (4, 8), (3, 4), (3, 6)):  # 4: strips of one column; 6: does not divide, rank 0 alone
            res[frames, w] = d.decode(torch.randn(1, 4, frames, 4, w, generator=torch.Generator().manual_seed(w)))
        torch.save((res, {k[1] for k in d.graphs if k[0] > 0}), f"{out}.{rank}")
    finally:
        dist.destroy_process_group()


def test_width_split_over_four_ranks(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_split_rank, (4, str(tmp_path / "init"), str(tmp_path / "out")), nprocs=4)
    (got, modes), *others = [torch.load(tmp_path / f"out.{r}") for r in range(4)]
    assert modes == {True, False} and all(m == {True} and set(o.values()) == {None} for o, m in others)
    vae = _vae(True)
    for (frames, w), y in got.items():
        z = torch.randn(1, 4, frames, 4, w, generator=torch.Generator().manual_seed(w))
        with torch.no_grad():
            want = vae.decode(z, return_dict=False)[0]
        assert y.shape == want.shape
        torch.testing.assert_close(y, want, rtol=0, atol=2e-5)  # convolutions of another width round differently
