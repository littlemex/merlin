"""``gen_attn`` of ``neuron/gen_attn_own_nki``, ``gen_attn_own2_nki`` and ``gen_attn_own3_nki`` (one rank's queries, all heads, all keys) in the NKI simulator, no device."""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.cosmos3_nano.model import core as C  # noqa: E402

BF16 = torch.bfloat16
LIMIT = 1.0e30


def _with(module, old, new, tmp_path):
    """``module`` with ``old`` replaced by ``new`` in its source."""
    text = open(module.__file__).read()
    assert text.count(old) == 1
    path = tmp_path / "changed_nki.py"
    path.write_text(text.replace(old, new))
    spec = importlib.util.spec_from_file_location("changed_nki", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules["changed_nki"] = m
    spec.loader.exec_module(m)
    return m


@pytest.mark.skipif(os.environ.get("NKI_SIMULATOR") != "1", reason="needs NKI_SIMULATOR=1")
@pytest.mark.parametrize("n,pad,nkv,ub,name", [
    *((*x, name) for name in ("gen_attn_own_nki", "gen_attn_own2_nki", "gen_attn_own3_nki")
      for x in ((576, 0, 4, 128), (608, 40, 2, 128), (256, 9, 2, 128), (548, 0, 2, 112), (516, 3, 2, 240))),
    *((*x, "gen_attn_own3_nki long") for x in ((608, 40, 2, 128), (548, 0, 2, 112), (516, 3, 2, 240)))])
def test_matches_attend_and_tells_an_overflow(n, pad, nkv, ub, name, tmp_path):
    nki = pytest.importorskip("nki")
    hop = pytest.importorskip("libtorch_neuronx_lite.nki.nki_hop")
    name, *long = name.split()
    G = importlib.import_module("merlin.serving.cosmos3_nano.neuron." + name)
    if long:  # its form for more than 12288 keys, which is too slow to simulate at such a size
        G = _with(G, "TWO = 12288", "TWO = 0", tmp_path)
    two = name == "gen_attn_own2_nki"  # one row sum per query

    N, nq = 4 * n, 4 * nkv
    off = -(-ub // 128) * 128 + 5  # a generated key that is not in the sample
    M = ub + N
    g = torch.Generator().manual_seed(n)
    q = torch.randn(n, nq, 128, generator=g).to(BF16)
    ang = torch.arange(n)[:, None] * C.rope_inv_freq(128, 1e4)
    cos, sin = (t.repeat(1, 2).to(BF16) for t in (ang.cos(), ang.sin()))
    qn = (26 * (0.5 + (torch.arange(128) * 7 % 128) / 128)).to(BF16)
    k, v = (torch.randn(M, nkv, 128, generator=g).to(BF16) for _ in range(2))
    keep = torch.arange(M) < M - 100
    keep[70:ub] = False  # the prompt's padding
    k[~keep], v[~keep] = 7.0, 100.0
    real = n - pad

    def along(i):  # the raw query i whose rotated form points along key off, which is not in the sample
        return C.apply_rope(k[off:off + 1].float(), cos[i:i + 1].float(), -sin[i:i + 1].float())[0] / qn.float()

    kernel = hop.wrap_nki(nki.jit(G.gen_attn))[2]
    mask = lambda m: torch.where(m, 0.0, G.MASKED).float()[:, None]  # noqa: E731

    def run():
        return kernel(q.reshape(n, -1).t().contiguous(), k.reshape(M, -1).t().contiguous(), v.reshape(M, -1).contiguous(),
                      mask(keep), mask(torch.arange(n) < real), cos.t().contiguous(), sin.t().contiguous(), qn)

    if pad:
        q[n - 1] = along(n - 1).repeat_interleave(4, 0)  # overflows, but is padding
    o, den = run()
    qr = C.apply_rope(C.rmsnorm(q.float(), qn.float(), 1e-6), cos.float(), sin.float())
    ref = C.attend(qr, k.float(), v.float(), keep[None])[:real]
    o = o.t().float()[:real]
    assert den.shape == ((nq, n) if two else (nkv, 4 * -(-n // 512)))
    assert bool(((den[:, :real] if two else den) > 0).all()) and bool((den <= LIMIT).all())
    assert not two or bool((den[:, real:] == 0).all())
    assert float((o - ref).norm() / ref.norm()) < 2e-2
    tail = slice((n - 1) // 512 * 512, real)
    assert float((o[tail] - ref[tail]).norm() / ref[tail].norm()) < 2e-2
    h, i = 5, real - 1  # a real query of head 5 whose peak is not in the sample
    q[i, h] = along(i)[h // 4]
    assert (~(run()[1] <= LIMIT)).nonzero().tolist() == [[h, i] if two else [h // 4, h % 4 * -(-n // 512) + i // 512]]
