"""The choice between the two own-query attention kernels, layer by layer, from the row sums of the calls (``engine.switch_layers``); no device."""

from __future__ import annotations

from collections import namedtuple
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.cosmos3_nano.neuron import engine as E  # noqa: E402

INF, NAN = float("inf"), float("nan")


@pytest.mark.parametrize("sums,wide,verdict,after", [
    ([1.0, 1e19, 1e-20], set(), "ok", set()),
    ([1.0, 1e25, 1.0], set(), "ok", {1}),  # near the limit: right, but switched for the next calls
    ([1.0, 1e25, 1.0], {1}, "ok", {1}),
    ([1.0, INF, NAN], set(), "again", {1}),  # layer 2 may only have had layer 1's NaN as input
    ([1e25, 1e31, NAN], {2}, "again", {0, 1, 2}),
    ([1.0, NAN, NAN], {1}, "exact", {1}),
    ([1.0, INF, 1e31], {2}, "again", {1, 2}),
])
def test_switch_layers(sums, wide, verdict, after):
    assert E.switch_layers(sums, wide) == verdict and wide == after


def _engine(narrow, wide, launches, L=5):
    """Fake layers that add 1. A layer in ``narrow`` (``wide``) overflows in the kernel with a shift per block (per query): NaN from there on."""
    W = namedtuple("W", "i sqkv")

    def kernel(name, trips):
        def f(x, den, cos, sin, k, v, ms, qmask, cosT, sinT, i, sqkv):
            launches.append((name, i))
            bad = bool(x.isnan().any())
            d = NAN if bad else INF if i in trips else 1.0
            return x + (NAN if i in trips else 1), torch.cat([den[1:], torch.tensor([d])])
        return f

    same = lambda x, *a: x * 1.0  # noqa: E731
    e = object.__new__(E.TPEngine)
    e.__dict__.update(dev=torch.device("cpu"), L=L, tp=1, rank=0, gen_small=(True, 12), gen_w=[(i,) for i in range(L)], gen_geom={}, split_geom={},
                      split_w=[W(i, 1) for i in range(L)], und_kv=E.OrderedDict(h=([(None, None)] * L, 4, 128)), den0=torch.zeros(L), den_seen=0.0,
                      reruns=0, _pend=E.deque(), pred=None, log=print, gen_gs={True: lambda x, *a: x + 10}, _fallback_ok=set(), _split_ok=set(),
                      wide_layers=set(), gen_split_g=kernel("block", narrow), gen_split_wide_g=kernel("query", wide), stream_in_g=same,
                      stream_out_g=same, _split_geometry=lambda *a: ((0, 0), (0, 0, 0), [(None, None)] * L, None))
    e._split_self_test = lambda n, S: e._split_ok.add((n, S))
    return e


@pytest.mark.parametrize("narrow,wide,want,reruns,layers", [((), (), 5, 0, set()), ((3,), (), 5, 1, {3}), ((1, 3), (), 5, 2, {1, 3}),
                                                            ((1, 3), (3,), 50, 3, {1, 3})])
def test_gen_switches_the_layers_that_overflow(monkeypatch, narrow, wide, want, reruns, layers):
    pytest.importorskip("nki")  # gen takes the mask constant from the kernel's module
    monkeypatch.setattr(E, "_GEN_ATTN", object())
    launches = []
    e = _engine(narrow, wide, launches)
    x, rope = torch.zeros(2304, 8), torch.zeros(2304, 4)
    out = e.gen("h", x, rope, rope)
    assert bool((out == want).all()) and e.reruns == reruns and e.wide_layers == layers
    assert launches[0] == ("query", 0) and len(launches) == 1 + 5 * (len(layers) + 1)  # loaded ahead; then one pass per layer found
    launches.clear()
    out = e.gen("h", x, None, None)  # the choice stays: no rerun unless the kernel with a shift per query overflows itself
    assert bool((out == want).all()) and e.reruns == reruns + bool(wide) and launches == [("query" if i in layers else "block", i) for i in range(5)]


def test_all_ranks_switch_the_same_layers(monkeypatch):
    """A rank without an overflow of its own takes over the sums of the others, and a NaN reaches the reduction as inf."""
    seen = []

    def reduce(t, op):
        seen.append(t.tolist())
        t.copy_(torch.maximum(t, torch.tensor([1.0, INF, 1.0])))

    monkeypatch.setattr(E.dist, "all_reduce", reduce)
    e = SimpleNamespace(tp=4, L=3, rank=1, den_seen=0.0, reruns=0, wide_layers=set())
    assert E.TPEngine._split_verdict(e, torch.tensor([9.0, 1.0, 1.0, NAN])) == "again"  # den holds more layers than the engine
    assert e.wide_layers == {1} and seen == [[1.0, 1.0, INF]]
