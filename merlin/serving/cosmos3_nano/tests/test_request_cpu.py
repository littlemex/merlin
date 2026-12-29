"""CPU check of ``decode_on_device``: the pipeline's decode goes to ``TPEngine.vae_decode`` on every rank and returns the same clip."""

from __future__ import annotations

import copy
from collections import deque

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from merlin.serving.cosmos3_nano.engine.pipeline import decode_on_device  # noqa: E402
from merlin.serving.cosmos3_nano.neuron import driver as D  # noqa: E402
from merlin.serving.cosmos3_nano.neuron import engine as E  # noqa: E402
from merlin.serving.cosmos3_nano.neuron import vae as V  # noqa: E402
from merlin.serving.cosmos3_nano.tests.test_vae_cpu import _vae  # noqa: E402


def test_pipeline_decode_goes_through_the_engine(monkeypatch):
    vae = _vae(True).to(torch.bfloat16)
    z = torch.randn(1, 4, 3, 4, 6).bfloat16()
    want = V.WanDecoder(copy.deepcopy(vae)).decode(z)
    with torch.no_grad():
        ref = vae.decode(z).sample.float()
    assert (want.float() - ref).norm() < 2e-2 * ref.norm()  # BF16: the decoder's norm rounds differently from diffusers'
    built = []
    monkeypatch.setattr(V, "build_decoder", lambda m, r, w: built.append((m, r, w)) or V.WanDecoder(copy.deepcopy(vae)))
    e = E.TPEngine.__new__(E.TPEngine)
    e.model, e.rank, e.tp, e.vae, e._pend = "path", 0, 1, None, deque([torch.zeros(2)])
    pipe = type("P", (), {})()
    pipe.vae = vae
    decode_on_device(pipe, D.Driver(e, 1))
    assert torch.equal(pipe.vae.decode(z.float()).sample, want)
    assert torch.equal(pipe.vae.decode(z, return_dict=False)[0], want)
    assert built == [("path", 0, 1)] and not e._pend
