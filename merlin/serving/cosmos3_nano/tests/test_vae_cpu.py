"""The staged Wan2.2 decoder (eager, CPU) against ``AutoencoderKLWan.decode`` on a tiny random model."""

from __future__ import annotations

import contextlib
import copy

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from merlin.serving.cosmos3_nano.neuron.vae import Strips, WanDecoder, _RMSNorm, _UpConv  # noqa: E402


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


@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("frames", [1, 2, 3, 4, 5, 6])
def test_two_later_frames_per_launch_equal_diffusers(residual, frames):
    vae = _vae(residual)
    z = torch.randn(1, 4, frames, 4, 6)
    with torch.no_grad():
        want = vae.decode(z, return_dict=False)[0]
    d = WanDecoder(copy.deepcopy(vae))
    d.later = 2
    got = d.decode(z)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=0, atol=2e-5)  # convolutions over more frames round differently
    assert {k[-1][2] for k in d.graphs if k[0] == 0} == ({1, 2} if frames >= 4 else {1})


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


@pytest.mark.parametrize("h, w", [(5, 7), (4, 6), (1, 1)])
@pytest.mark.parametrize("bias", [True, False])
def test_folded_upsample_equals_upsample_and_convolution(h, w, bias):
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(3, 5, 3, padding=1, bias=bias).double()
    strips = Strips(0, 4, torch.float64)
    strips.widen = lambda x: torch.nn.functional.pad(x, (1, 1))  # both edges of the frame
    up = _UpConv(conv, strips)
    x = torch.randn(2, 3, h, w, dtype=torch.float64)
    want = conv(x.repeat_interleave(2, -1).repeat_interleave(2, -2))
    assert torch.equal(up(x), want)
    strips.on = True
    torch.testing.assert_close(up(x), want, rtol=0, atol=1e-6)  # the folded kernel is summed in FP32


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
        # width 4: strips of one column; width 6: does not divide, rank 0 alone
        for frames, w in ((1, 8), (2, 8), (4, 8), (5, 8), (6, 8), (3, 4), (5, 6)):
            res[frames, w] = d.decode(torch.randn(1, 4, frames, 4, w, generator=torch.Generator().manual_seed(w)))
        modes = {(k[1], k[-1][2]) for k in d.graphs if k[0] <= 1}  # (split, latent frames per launch), first two stages
        # The first stage on strips, frames 2 and 3 in one launch, against one by one.
        z = torch.randn(1, 4, 4, 4, 8, generator=torch.Generator().manual_seed(8)).chunk(world, -1)[rank]
        with torch.no_grad():
            state, one = [], []
            for t in range(4):
                if t == 2:
                    two, _ = d._run(0, z[:, :, 2:], state, False, True)
                y, state = d._run(0, z[:, :, t:t + 1], state, t == 0, True)
                one.append(y)
        torch.testing.assert_close(two, torch.cat(one[2:], 2), rtol=0, atol=2e-5)
        torch.save((res, modes), f"{out}.{rank}")
    finally:
        dist.destroy_process_group()


def test_width_split_over_four_ranks(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_split_rank, (4, str(tmp_path / "init"), str(tmp_path / "out")), nprocs=4)
    (got, modes), *others = [torch.load(tmp_path / f"out.{r}") for r in range(4)]
    strips = {(True, 1), (True, 2)}  # (split, latent frames per launch): two per launch on strips only
    assert modes == strips | {(False, 1)} and all(m == strips and set(o.values()) == {None} for o, m in others)
    vae = _vae(True)
    for (frames, w), y in got.items():
        z = torch.randn(1, 4, frames, 4, w, generator=torch.Generator().manual_seed(w))
        with torch.no_grad():
            want = vae.decode(z, return_dict=False)[0]
        assert y.shape == want.shape
        torch.testing.assert_close(y, want, rtol=0, atol=2e-5)  # convolutions of another width round differently


@pytest.mark.parametrize("compiled, kernel", [(True, False), (False, False), (True, True)])
def test_compiler_arguments_reach_only_tested_graphs_without_the_kernel(monkeypatch, compiled, kernel):
    from merlin.serving.cosmos3_nano.neuron import vae as module

    shape = (8, 4, 2)
    seen = []
    monkeypatch.setattr(module, "CC_ARGS", {(1, shape): ["-O3"]})
    monkeypatch.setattr(module, "_cc_args", lambda args: seen.append(args) or contextlib.nullcontext())
    monkeypatch.setattr(WanDecoder, "fused", {shape})
    d = WanDecoder(_vae(True), compile_fn=(lambda f: f) if compiled else None, world=4, kernel=object() if kernel else None)

    def stage(x, cache, idx, first):
        cache[0], idx[0] = x, 1
        return x

    d.stages = [stage, stage]
    x, full = torch.zeros(1, 1, *shape), torch.zeros(1, 1, 2, 4, 2)
    for i, y, state, split in ((1, x, [], True), (1, x, ["Rep"], True), (1, x, [full], False), (0, x, [full], True), (1, x[:, :, :4], [full], True)):
        d._run(i, y, state, not state, split)
    assert seen == [None] * 5
    d._run(1, x, [full], False, True)
    d._run(1, x, [full], False, True)
    assert seen[5:] == [["-O3"] if compiled and not kernel else None, None]  # once: later calls run the compiled graph


def test_no_compiler_arguments_for_a_stage_with_the_kernel():
    (t, h, w), = WanDecoder.fused
    for kernel, want in ((None, ["-O3"]), (object(), None)):
        d = WanDecoder(_vae(True), compile_fn=lambda f: f, world=4, kernel=kernel)
        d.strips.on = d.full = True
        assert d._args(4, torch.empty(1, 8, t, h, w, device="meta")) == want


def _fused_rank(rank, world, init, out):
    import torch.distributed as dist
    import torch.nn.functional as F

    calls = []

    def kernel(x, halo, cache, cache_halo, gamma, w, b, res=None):  # what vae_nsconv_nki.nsconv3d computes, in torch
        calls.append(tuple(x.shape))
        act = lambda v, d: F.silu(F.normalize(v, dim=d) * gamma.view(-1, *[1] * (v.dim() - 1 - d)))
        v = torch.cat((cache, act(x, 0)), 1)
        sides = torch.cat((cache_halo, act(halo, 1)), 2)[..., None]
        y = F.conv3d(F.pad(torch.cat((sides[0], v, sides[1]), -1), (0, 0, 1, 1))[None], w.permute(4, 0, 1, 2, 3), b[:, 0])[0]
        y = y if res is None else y + res
        return y, torch.stack((y[..., -1], y[..., 0])), v[:, -2:]

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init}", rank=rank, world_size=world)
    try:
        WanDecoder.fused = {(8, 32, 16), (8, 16, 8), (4, 32, 16)}
        d = WanDecoder(_vae(True), rank=rank, world=world, kernel=kernel)
        y = d.decode(torch.randn(1, 4, 7, 4, 8, generator=torch.Generator().manual_seed(1)))
        torch.save((y, calls), f"{out}.{rank}")
    finally:
        dist.destroy_process_group()


def test_fused_blocks_equal_the_plain_ones(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_fused_rank, (4, str(tmp_path / "init"), str(tmp_path / "out")), nprocs=4)
    (got, calls), *others = [torch.load(tmp_path / f"out.{r}") for r in range(4)]
    assert calls and all(c == calls for _, c in others)
    z = torch.randn(1, 4, 7, 4, 8, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = _vae(True).decode(z, return_dict=False)[0]
    torch.testing.assert_close(got, want, rtol=0, atol=2e-5)
