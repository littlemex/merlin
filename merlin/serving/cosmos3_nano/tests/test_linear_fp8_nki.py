"""``neuron/linear_fp8_nki.linear`` (FP8 x FP8 double_row projections) in the NKI simulator against its host form, no device."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.cosmos3_nano.model import fp8 as F8  # noqa: E402

BF16 = torch.bfloat16


@pytest.mark.skipif(os.environ.get("NKI_SIMULATOR") != "1", reason="needs NKI_SIMULATOR=1")
@pytest.mark.parametrize("n,H,out,norm", [(516, 512, 768, True), (516, 512, 256, False), (292, 256, 512, True), (1028, 256, 256, False)])
def test_matches_the_host_form(n, H, out, norm):
    nki = pytest.importorskip("nki")
    hop = pytest.importorskip("libtorch_neuronx_lite.nki.nki_hop")
    from merlin.serving.cosmos3_nano.neuron import linear_fp8_nki as L

    g = torch.Generator().manual_seed(n)
    x = torch.randn(n, H, generator=g) * torch.logspace(-2, 2, n)[:, None]
    x[5] = 0  # a padded token
    x16 = x.to(BF16)
    ln = (1 + 0.3 * torch.randn(H, generator=g)).to(BF16)
    res = torch.randn(n, out, generator=g)
    w = torch.randn(H, out, generator=g) * torch.logspace(-2, 0, out)
    q, s = F8.per_channel(w)
    wm = L.pack_linear(q)
    assert torch.equal(L.unpack_linear(wm).view(torch.uint8), q.view(torch.uint8))
    xk, by = (x, ln) if norm else (x16, res.t().contiguous())
    a, b = hop.wrap_nki(nki.jit(L.linear))[2](xk.t().contiguous(), by, wm.view(torch.uint8), s)
    r = torch.rsqrt(x16.float().pow(2).mean(1, keepdim=True) + L.EPS) if norm else 1.0
    ref = F8.matmul_x8(x16.float() * ln.float() if norm else x16.float(), q, s) * r
    if norm:
        assert a.shape == (H, n) and b.shape == (out - H, n)
        y = torch.cat([a, b]).t().float()
        assert not y[5].any()
    else:
        assert a.dtype == torch.float32 and torch.equal(b, a.to(BF16)) and torch.equal(a.t()[5], res[5])
        y = a.t() - res
        ref = ref.to(BF16).float()
        assert float((a.t() - (res + ref)).abs().max()) < 5e-3 * float(ref.abs().max())
        return
    err = (y - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-20)
    assert float(err.max()) < 5e-3


@pytest.mark.skipif(os.environ.get("NKI_SIMULATOR") != "1", reason="needs NKI_SIMULATOR=1")
@pytest.mark.parametrize("n,H,out,norm", [(836, 256, 512, True), (1028, 256, 512, True), (1540, 256, 256, False), (1028, 256, 256, False)])
def test_groups_of_passes_are_exact(n, H, out, norm):
    """Two passes per weight load give bit for bit what a call for each pass gives."""
    nki = pytest.importorskip("nki")
    hop = pytest.importorskip("libtorch_neuronx_lite.nki.nki_hop")
    from merlin.serving.cosmos3_nano.neuron import linear_fp8_nki as L

    g = torch.Generator().manual_seed(n)
    x, w = torch.randn(H, n, generator=g), torch.randn(H, out, generator=g)
    q, s = F8.per_channel(w)
    by = torch.randn(H, generator=g).to(BF16) if norm else torch.randn(out, n, generator=g)
    x = x if norm else x.to(BF16)
    k = hop.wrap_nki(nki.jit(L.linear))[2]
    wm = L.pack_linear(q).view(torch.uint8)
    part = lambda t, i: t[:, i:i + 512].contiguous()  # noqa: E731
    alone = [k(part(x, i), by if norm else part(by, i), wm, s) for i in range(0, n, 512)]
    for a, b in zip(k(x, by, wm, s), zip(*alone)):
        assert torch.equal(a, torch.cat(b, 1))
