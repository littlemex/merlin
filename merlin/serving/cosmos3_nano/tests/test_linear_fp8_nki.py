"""``neuron/linear_fp8_nki.linear`` (FP8 x FP8 double_row projections) in the NKI simulator against its host form, no device."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.cosmos3_nano.model import fp8 as F8  # noqa: E402

BF16 = torch.bfloat16


@pytest.mark.skipif(os.environ.get("NKI_SIMULATOR") != "1", reason="needs NKI_SIMULATOR=1")
@pytest.mark.parametrize("n,H,out,norm", [(516, 512, 256, True), (516, 512, 256, False), (292, 256, 384, True), (1028, 256, 256, False)])
def test_matches_the_host_form(n, H, out, norm):
    nki = pytest.importorskip("nki")
    hop = pytest.importorskip("libtorch_neuronx_lite.nki.nki_hop")
    from merlin.serving.cosmos3_nano.neuron import linear_fp8_nki as L

    g = torch.Generator().manual_seed(n)
    x = (torch.randn(n, H, generator=g) * torch.logspace(-2, 2, n)[:, None]).to(BF16)
    x[5] = 0  # a padded token
    ln = (1 + 0.3 * torch.randn(H, generator=g)).to(BF16) if norm else torch.ones(1, dtype=BF16)
    w = torch.randn(H, out, generator=g) * torch.logspace(-2, 0, out)
    q, s = F8.per_channel(w)
    wm = L.pack_linear(q)
    assert torch.equal(L.unpack_linear(wm).view(torch.uint8), q.view(torch.uint8))
    y = hop.wrap_nki(nki.jit(L.linear))[2](x.t().contiguous(), ln, wm.view(torch.uint8), s).t().float()
    r = torch.rsqrt(x.float().pow(2).mean(1, keepdim=True) + L.EPS) if norm else 1.0
    ref = F8.matmul_x8(x.float() * ln.float(), q, s) * r
    assert not y[5].any()
    err = (y - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-20)
    assert float(err.max()) < 5e-3
