"""NKI simulator checks (no device) of ``neuron/gen_attn_nki.gen_attn`` against ``model.core.attend``."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
nki = pytest.importorskip("nki")
pytest.importorskip("libtorch_neuronx_lite")

from merlin.serving.cosmos3_nano.model import core as C  # noqa: E402
from merlin.serving.cosmos3_nano.neuron import gen_attn_nki as G  # noqa: E402

pytestmark = pytest.mark.skipif(os.environ.get("NKI_SIMULATOR") != "1", reason="needs NKI_SIMULATOR=1")
BF16 = torch.bfloat16


def _inputs(N, U, Ub, n, seed=0, nq=8, nkv=2):
    g = torch.Generator().manual_seed(seed)
    M = Ub + N
    q = torch.randn(N, nq, 128, generator=g).to(BF16)
    k, v = (torch.randn(M, nkv, 128, generator=g).to(BF16) for _ in range(2))
    keep = torch.zeros(M, dtype=torch.bool)
    keep[:U] = True
    keep[Ub:Ub + n] = True
    k[~keep] = 7.0  # padded rows must not leak
    v[~keep] = 100.0
    return q, k, v, keep


def _run(q, k, v, keep):
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    N, nq, hd = q.shape
    M, nkv, _ = k.shape
    bias = torch.where(keep, 0.0, G.MASKED).float()[:, None]
    fn = wrap_nki(nki.jit(G.gen_attn))[2]
    o = fn(q.permute(1, 2, 0).reshape(nq * hd, N).contiguous(), k.permute(1, 2, 0).reshape(nkv * hd, M).contiguous(),
           v.reshape(M, nkv * hd).contiguous(), bias)
    return o.t()


@pytest.mark.parametrize("big", [1.0, 90.0])  # 90: row maxima up to several hundred, as on real activations
@pytest.mark.parametrize("N,U,Ub,n,nq", [
    (128, 100, 128, 64, 8),  # one block per head: the pipeline runs across the heads only
    (128, 100, 128, 64, 2),  # one block per program: no partner at all
    (640, 70, 128, 577, 8),  # two blocks, the last one short: neighbours of different widths both ways
    (1024, 128, 128, 1024, 8),  # two full blocks
    (1280, 70, 128, 1200, 8),  # three blocks, the last one short
    (640, 130, 512, 300, 8),  # key tiles that are padding only, in both padded ranges; a query block of padding only
])
def test_matches_attend(N, U, Ub, n, nq, big):
    q, k, v, keep = _inputs(N, U, Ub, n, seed=N, nq=nq)
    q[: N // 2] *= big
    out = _run(q, k, v, keep).float()
    f32 = C.attend(q.float(), k.float(), v.float(), keep[None])
    b16 = C.attend(q, k, v, keep[None]).float()
    rel = lambda a: float((a - f32).norm() / f32.norm())  # noqa: E731
    print(f"N={N}: kernel rel {rel(out):.2e}, attend bf16 rel {rel(b16):.2e}")
    assert bool(out.isfinite().all())
    assert rel(out) < 1.5 * rel(b16) + 1e-3


def test_cache_key_covers_the_helpers():
    """The on-disk kernel cache hashes the source of ``gen_attn`` only: nothing it calls may live outside it."""
    import inspect

    fns = {n for n, f in vars(G).items() if inspect.isfunction(f) and f.__module__ == G.__name__}
    assert fns == {"gen_attn"}


@pytest.mark.parametrize("scale,ok", [(1.0, True), (1.02, False), (float("nan"), False)])
def test_engine_self_test(monkeypatch, scale, ok):
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.cosmos3_nano.neuron import engine as E

    fn = wrap_nki(nki.jit(G.gen_attn))[2]
    monkeypatch.setattr(E, "_GEN_ATTN", lambda *a: fn(*a) * scale)
    run = lambda: E.gen_attn_self_test(lambda f: f, torch.device("cpu"), 8, 2, 128, N=256)  # noqa: E731
    if ok:
        assert run() < 5e-3
    else:
        with pytest.raises(RuntimeError, match="self-test failed"):
            run()
