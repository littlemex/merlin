"""NKI simulator checks (no device) of ``neuron/vae_nsconv_nki.nsconv3d`` against norm, SiLU and convolution in FP32."""

from __future__ import annotations

import inspect
import os

import pytest

torch = pytest.importorskip("torch")
nki = pytest.importorskip("nki")
pytest.importorskip("libtorch_neuronx_lite")

from merlin.serving.cosmos3_nano.neuron import vae_nsconv_nki as V  # noqa: E402

sim = pytest.mark.skipif(os.environ.get("NKI_SIMULATOR") != "1", reason="needs NKI_SIMULATOR=1")


@sim
@pytest.mark.parametrize("cin,cout,t,h,w,edge,res", [
    (128, 128, 2, 8, 12, False, True),
    (128, 128, 2, 8, 12, True, False),
    (256, 128, 1, 11, 26, False, False),  # one frame; odd height: the two programs take different numbers of rows
    (256, 256, 5, 14, 104, False, True),  # several windows in rows and time, boxes of two widths
    (1024, 256, 2, 4, 26, False, False),  # the weights are taken in turns
])
def test_matches_reference(cin, cout, t, h, w, edge, res):
    assert V.self_test(V.make_kernel(), lambda f: f, torch.device("cpu"), cin, cout, t, h, w, edge=edge, res=res) < 3e-3


@sim
def test_self_test_catches_a_wrong_kernel():
    k = V.make_kernel()
    with pytest.raises(RuntimeError, match="self-test failed"):
        V.self_test(lambda *a: [v * 1.02 for v in k(*a)], lambda f: f, torch.device("cpu"), 128, 128, 1, 4, 8)


def test_cache_key_covers_the_helpers():
    """The on-disk kernel cache hashes the source of ``nsconv3d`` only: it may call nothing outside it."""
    fns = {n for n, f in vars(V).items() if inspect.isfunction(f) and f.__module__ == V.__name__}
    assert not (fns - {"nsconv3d"}) & set(V.nsconv3d.__code__.co_names)
