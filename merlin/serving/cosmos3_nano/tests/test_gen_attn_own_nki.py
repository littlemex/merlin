"""``neuron/gen_attn_own_nki.gen_attn`` (one rank's queries, all heads, all keys) in the NKI simulator, no device."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.cosmos3_nano.model import core as C  # noqa: E402

BF16 = torch.bfloat16
LIMIT = 1.0e30


@pytest.mark.skipif(os.environ.get("NKI_SIMULATOR") != "1", reason="needs NKI_SIMULATOR=1")
@pytest.mark.parametrize("n,pad,nkv,ub", [(576, 0, 4, 128), (608, 40, 2, 128), (256, 9, 2, 128), (548, 0, 2, 112), (516, 3, 2, 240)])
def test_matches_attend_and_tells_an_overflow(n, pad, nkv, ub):
    nki = pytest.importorskip("nki")
    hop = pytest.importorskip("libtorch_neuronx_lite.nki.nki_hop")
    from merlin.serving.cosmos3_nano.neuron import gen_attn_own_nki as G

    N, nq = 4 * n, 4 * nkv
    off = -(-ub // 128) * 128 + 5  # a generated key that is not in the sample
    M = ub + N
    g = torch.Generator().manual_seed(n)
    q = torch.randn(n, nq, 128, generator=g).to(BF16)
    q[: n // 2] *= 20
    k, v = (torch.randn(M, nkv, 128, generator=g).to(BF16) for _ in range(2))
    keep = torch.arange(M) < M - 100
    keep[70:ub] = False  # the prompt's padding
    k[~keep], v[~keep] = 7.0, 100.0
    real = n - pad
    if pad:
        q[n - 1] = 40 * k[off].repeat_interleave(4, 0)  # overflows, but is padding
    kernel = hop.wrap_nki(nki.jit(G.gen_attn))[2]
    mask = lambda m: torch.where(m, 0.0, G.MASKED).float()[:, None]  # noqa: E731

    def run():
        return kernel(q.reshape(n, -1).t().contiguous(), k.reshape(M, -1).t().contiguous(), v.reshape(M, -1).contiguous(),
                      mask(keep), mask(torch.arange(n) < real))

    o, den = run()
    ref = C.attend(q.float(), k.float(), v.float(), keep[None])[:real]
    o = o.t().float()[:real]
    assert den.shape == (nkv, 4 * -(-n // 512)) and bool(((den > 0) & (den <= LIMIT)).all())
    assert float((o - ref).norm() / ref.norm()) < 5e-3
    tail = slice((n - 1) // 512 * 512, real)
    assert float((o[tail] - ref[tail]).norm() / ref[tail].norm()) < 1e-2
    h, i = 5, real - 1  # a real query of head 5 whose peak is not in the sample
    q[i, h] = 40 * k[off, h // 4]
    assert (~(run()[1] <= LIMIT)).nonzero().tolist() == [[h // 4, h % 4 * -(-n // 512) + i // 512]]
