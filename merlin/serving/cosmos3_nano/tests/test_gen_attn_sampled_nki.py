"""``neuron/gen_attn_sampled_nki.gen_attn`` in the NKI simulator (no device), and the engine's fallback on the CPU."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.cosmos3_nano.model import core as C  # noqa: E402
from merlin.serving.cosmos3_nano.neuron import engine as E  # noqa: E402

BF16 = torch.bfloat16
sim = pytest.mark.skipif(os.environ.get("NKI_SIMULATOR") != "1", reason="needs NKI_SIMULATOR=1")


def _kernel():
    nki = pytest.importorskip("nki")
    hop = pytest.importorskip("libtorch_neuronx_lite.nki.nki_hop")
    from merlin.serving.cosmos3_nano.neuron import gen_attn_sampled_nki as G

    return hop.wrap_nki(nki.jit(G.gen_attn))[2]


def _inputs(N, U, Ub, n, amp):
    g = torch.Generator().manual_seed(N)
    M = Ub + N
    q = torch.randn(N, 8, 128, generator=g).to(BF16)
    q[: N // 2] *= amp
    k, v = (torch.randn(M, 2, 128, generator=g).to(BF16) for _ in range(2))
    keep = torch.zeros(M, dtype=torch.bool)
    keep[:U] = keep[Ub:Ub + n] = True
    k[~keep], v[~keep] = 7.0, 100.0
    return q, k, v, keep


def _run(q, k, v, keep):
    N, M = q.shape[0], k.shape[0]
    return _kernel()(q.permute(1, 2, 0).reshape(1024, N).contiguous(), k.permute(1, 2, 0).reshape(256, M).contiguous(),
                     v.reshape(M, 256).contiguous(), torch.where(keep, 0.0, -1.0e30).float()[:, None])


@sim
@pytest.mark.parametrize("N,U,Ub,n", [(1024, 128, 128, 1024), (1280, 70, 128, 1200), (640, 200, 256, 577)])
def test_matches_attend(N, U, Ub, n):
    q, k, v, keep = _inputs(N, U, Ub, n, 20)
    q[N - 1] = 40 * k[Ub + 5].repeat_interleave(4, 0)  # overflows; a padded query unless n == N
    if n == N:
        q[N - 1] = 0
    o, den = _run(q, k, v, keep)
    o, ref = o.t().float()[:n], C.attend(q.float(), k.float(), v.float(), keep[None])[:n]
    assert den.shape == (2, 4 * -(-N // 512)) and bool((den <= E.DEN_LIMIT).all()) and bool((den > 0).all())
    assert float((o - ref).norm() / ref.norm()) < 5e-3


@sim
@pytest.mark.parametrize("scale,trips", [(12, False), (17, True), (40, True)])  # row sums: safe, finite > 1e30, infinite
def test_row_sum_tells_an_overflow(scale, trips):
    q, k, v, keep = _inputs(1024, 128, 128, 1000, 1)
    q[600, 5] = scale * k[128 + 5, 1]  # one query of head 5 (KV head 1), its peak is not in the sample
    o, den = _run(q, k, v, keep)
    bad = ~(den <= E.DEN_LIMIT)
    assert bad.nonzero().tolist() == ([[1, 1 * 2 + 1]] if trips else [])  # head 5 = the KV head's second; second block
    if not trips:
        ref = C.attend(q.float(), k.float(), v.float(), keep[None])[600]
        assert float((o.t()[600].float() - ref).norm() / ref.norm()) < 2e-2


@sim
def test_self_test(monkeypatch):
    fn = _kernel()
    run = lambda: E.gen_attn_sampled_self_test(lambda f: f, torch.device("cpu"), 8, 2, 128, N=1024, Ub=128)  # noqa: E731
    monkeypatch.setattr(E, "_GEN_ATTN_SAMPLED", fn)
    assert run() < 5e-3
    for broken in (lambda *a: (fn(*a)[0] * 1.02, fn(*a)[1]), lambda *a: (fn(*a)[0], fn(*a)[1].clamp(max=1.0))):
        monkeypatch.setattr(E, "_GEN_ATTN_SAMPLED", broken)
        with pytest.raises(RuntimeError, match="self-test failed"):
            run()


def test_cache_key_covers_helpers_and_constants():
    """The on-disk kernel cache hashes the source of ``gen_attn`` only."""
    pytest.importorskip("nki")
    import inspect

    from merlin.serving.cosmos3_nano.neuron import gen_attn_sampled_nki as G

    assert {n for n, f in vars(G).items() if inspect.isfunction(f) and f.__module__ == G.__name__} == {"gen_attn"}
    assert not {"STRIDE", "MARGIN"} & set(vars(G))


@pytest.mark.parametrize("den,rerun", [([1.0, 2.0], False), ([1.0, 1e30], False), ([1e31, 1.0], True),
                                       ([float("inf"), 1.0], True), ([float("nan"), 1.0], True)])
def test_gen_reruns_the_whole_call_from_the_kept_input(monkeypatch, den, rerun):
    """Fake layers: the sampled one adds 1 and reports ``den``, the exact one adds 10."""
    pytest.importorskip("nki")  # gen takes the mask constant from the kernel's module
    monkeypatch.setattr(E, "_GEN_ATTN", object())
    monkeypatch.setattr(E, "GEN_SAMPLED_MIN", 2048)
    e = object.__new__(E.TPEngine)
    e.__dict__.update(dev=torch.device("cpu"), L=2, tp=1, rank=0, gen_small=(True, 12), gen_w=[(0,), (1,)], gen_geom={},
                      und_kv=E.OrderedDict(h=([(None, None)] * 2, 4, 128)), den0=torch.zeros(2), den_seen=0.0, reruns=0,
                      _pend=E.deque(), _sampled_self_test=lambda *a: None, pred=None, log=print,
                      gen_gs={True: lambda x, *a: x + 10},
                      gen_smp_g=lambda x, d, cos, sin, k, v, m, i: (x + 1, torch.cat([d[1:], torch.tensor([den[i]])])))
    rope = torch.zeros(2300, 4)
    out = e.gen("h", torch.zeros(2300, 8), rope, rope)
    assert out.shape == (2300, 8) and bool((out == (20 if rerun else 2)).all()) and e.reruns == int(rerun)


def test_flag_is_combined_before_the_branch(monkeypatch):
    """A rank without an overflow of its own follows a rank that has one."""
    seen = []
    monkeypatch.setattr(E.dist, "all_reduce", lambda t, op: (seen.append(int(t)), t.fill_(1)))
    e = SimpleNamespace(tp=4, L=2, rank=1, den_seen=0.0)
    assert E.TPEngine._sampled_failed(e, torch.ones(2)) and seen == [0]


def test_first_call_of_a_shape_launches_the_exact_layer_once(monkeypatch):
    """The fallback's graph must be compiled before an overflow needs it, once per shape, after the self-test."""
    seen = []
    monkeypatch.setattr(E, "gen_attn_sampled_self_test", lambda *a: (seen.append("test"), 0.0)[1])
    cfg = SimpleNamespace(num_attention_heads=32, num_key_value_heads=8, head_dim=128)
    e = SimpleNamespace(cfg=cfg, tp=4, rank=0, dev=None, _comp=None, _sampled_ok=set(), log=print)
    exact = lambda: (seen.append("exact"), torch.zeros(4))[1]  # noqa: E731
    for shape in ((9472, 128), (9472, 128), (9472, 256)):
        E.TPEngine._sampled_self_test(e, *shape, exact)
    assert seen == ["test", "exact"] * 2
