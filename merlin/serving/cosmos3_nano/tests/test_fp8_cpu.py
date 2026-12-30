"""CPU checks of model/fp8.py: Trainium's range, per-token scales, shards of an FP8 checkpoint."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.cosmos3_nano.model import fp8 as F  # noqa: E402
from merlin.serving.cosmos3_nano.model.config import Cosmos3Config  # noqa: E402
from merlin.serving.cosmos3_nano.model.weights import GEN, Source, load_path  # noqa: E402
from merlin.serving.cosmos3_nano.tests.test_reference_cpu import _rand_sd, _rel  # noqa: E402


def test_halved_bytes_mean_the_same_in_both_encodings():
    b = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(F.FP8)
    v, h = b.float(), F.halve(b)
    ok = v.isfinite()
    assert int(((h.view(torch.uint8).int() >> 3) & 15)[ok].max()) < 15 and float(h.float()[ok].abs().max()) == 224.0
    assert float((2 * h.float() - v)[ok].abs().max()) <= 2**-9


def test_per_token_scale_is_a_power_of_two_and_never_saturates():
    x = torch.randn(64, 512, generator=torch.Generator().manual_seed(0)) * torch.logspace(-6, 6, 64)[:, None]
    x[7] = 0
    q, a = F.quant_rows(x)
    assert float(q.abs().max()) <= F.FP8_MAX and bool(q.isfinite().all()) and not q[7].any()
    keep = torch.arange(64) != 7
    m, _ = torch.frexp(a[keep])
    assert bool((m == 0.5).all()) and _rel((q * a)[keep], x[keep]) < 0.04


def test_matmul_error_is_that_of_fp8():
    g = torch.Generator().manual_seed(1)
    x, w = torch.randn(32, 1024, generator=g), torch.randn(1024, 256, generator=g) * torch.logspace(-3, 0, 256)
    y = F.matmul_x8(x, *F.per_channel(w))
    assert 1e-3 < _rel(y, x @ w) < 0.05


def test_load_path_of_the_gen_tower_in_shards():
    cfg = Cosmos3Config.tiny()
    sd, plain = dict(_rand_sd(cfg, 3)), dict(_rand_sd(cfg, 3))
    for f in F.QUANT:
        k = f"layers.0.{GEN[f]}"
        s = plain[k + ".weight"].float().abs().max() / 448.0
        sd[k + ".weight"] = (plain[k + ".weight"].float() / s).to(F.FP8)
        sd[k + ".weight_scale"], sd[k + ".input_scale"] = s, torch.tensor(0.25)
        plain[k + ".weight"] = sd[k + ".weight"].float() * s
    for rank in range(2):
        w, sw, si = F.load_path_fp8(Source(sd), cfg, 0, GEN, tp=2, rank=rank)
        ref = load_path(Source(plain), cfg, 0, GEN, torch.float32, tp=2, rank=rank)
        assert set(sw) == set(si) == set(F.QUANT) and si["wq"] == 0.25
        for f in F.QUANT:
            assert _rel(getattr(w, f).float() * sw[f], getattr(ref, f)) < 1e-3, f


def test_the_flag_is_refused_without_the_flags_it_needs():
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if not k.startswith("COSMOS3_")}
    r = subprocess.run([sys.executable, "-c", "import merlin.serving.cosmos3_nano.neuron.engine"],
                       env=dict(env, COSMOS3_GEN_FP8="/some/dir"), capture_output=True, text=True)
    assert r.returncode and "COSMOS3_GEN_FP8 needs" in r.stderr
