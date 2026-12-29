"""CPU checks of the FP8 decode path: re-encoding for Trainium's e4m3, shards, and a layer against its dequantized twin."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.cosmos3_nano.model import core as C  # noqa: E402
from merlin.serving.cosmos3_nano.model import fp8 as F  # noqa: E402
from merlin.serving.cosmos3_nano.model.config import Cosmos3Config  # noqa: E402
from merlin.serving.cosmos3_nano.model.weights import UND, Source, load_path  # noqa: E402
from merlin.serving.cosmos3_nano.neuron import engine as E  # noqa: E402
from merlin.serving.cosmos3_nano.tests.test_reference_cpu import _rand_sd, _rel  # noqa: E402


def _fp8_sd(cfg):
    """A random state dict quantized as the checkpoint is (per-tensor max -> 448), and its dequantized twin."""
    q, d = dict(_rand_sd(cfg, 3)), dict(_rand_sd(cfg, 3))
    for f in F.QUANT:
        k = f"layers.0.{UND[f]}.weight"
        s = d[k].float().abs().max() / 448.0
        q[k] = (d[k].float() / s).to(F.FP8)
        q[f"layers.0.{UND[f]}.weight_scale"] = s
        d[k] = q[k].float() * s
    return q, d


def test_halved_bytes_mean_the_same_in_both_encodings():
    b = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(F.FP8)
    v = b.float()
    ok = v.isfinite()
    h = F.halve(b)
    exp = (h.view(torch.uint8).int() >> 3) & 15
    assert int(exp[ok].max()) < 15 and float(h.float()[ok].abs().max()) == 224.0
    assert float((2 * h.float() - v)[ok].abs().max()) <= 2**-9


def test_dec_layer_matches_dequantized_weights():
    cfg = Cosmos3Config.tiny()
    q, d = _fp8_sd(cfg)
    w8, s = F.load_path_fp8(Source(q), cfg, 0, UND)
    assert all(getattr(w8, f).dtype == F.FP8 for f in F.QUANT)
    # The loader rounds the norms to BF16, as the BF16 path does: give the reference the same norms.
    ref_w = load_path(Source(d), cfg, 0, UND, torch.float32)._replace(
        **{f: getattr(w8, f).float() for f in C.PathW._fields if f not in F.QUANT})
    f32 = C.PathW(*[t if t.dtype == F.FP8 else t.float() for t in w8])
    torch.manual_seed(0)
    x = torch.randn(1, cfg.hidden_size)
    cos, sin = C.mrope_cos_sin(torch.tensor([3]), cfg.head_dim, cfg.rope_theta, cfg.rope_axes_dim, torch.float32)
    kc, vc = (torch.randn(8, cfg.num_key_value_heads, cfg.head_dim) for _ in range(2))
    k2, v2 = kc.clone(), vc.clone()
    kw = dict(hd=cfg.head_dim, eps=cfg.rms_norm_eps, tp=1)
    ref = E.dec_body(x, cos, sin, torch.tensor([3]), kc, vc, *ref_w, **kw)
    out = E.dec_fp8_group_body(x, cos, sin, torch.tensor([3]), k2, v2, *f32, s, **kw)
    print(f"rel {_rel(out, ref):.1e}")
    assert _rel(out, ref) < 1e-4 and _rel(k2, kc) < 1e-4 and _rel(v2, vc) < 1e-4
    wrong = E.dec_fp8_group_body(x, cos, sin, torch.tensor([3]), kc.clone(), vc.clone(), *f32, s * 0.5, **kw)
    assert _rel(wrong, ref) > 1e-2  # an undoubled scale must not pass


@pytest.mark.parametrize("f", F.QUANT)
def test_shards_cover_the_weight(f):
    cfg = Cosmos3Config.tiny()
    q, _ = _fp8_sd(cfg)
    if not cfg.tp_ok(2):
        pytest.skip("tiny config does not split")
    full = getattr(F.load_path_fp8(Source(q), cfg, 0, UND)[0], f)
    parts = [getattr(F.load_path_fp8(Source(q), cfg, 0, UND, 2, r)[0], f) for r in range(2)]
    assert torch.equal(torch.cat(parts, 1 if f in ("wq", "wk", "wv", "wg", "wu") else 0).float(), full.float())
