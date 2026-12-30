"""CPU checks of the vision heads in the engine (COSMOS3_GEN_ATTN_NKI=1 path): the real ``TPEngine`` methods at tp=1 with
uncompiled graph bodies, against the path that keeps the heads on the host."""

from __future__ import annotations

from collections import OrderedDict, deque
from functools import partial

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.cosmos3_nano.model import core as C  # noqa: E402
from merlin.serving.cosmos3_nano.model.config import Cosmos3Config  # noqa: E402
from merlin.serving.cosmos3_nano.model.reference import Cosmos3Omni  # noqa: E402
from merlin.serving.cosmos3_nano.model.weights import GEN, UND, Source, load_heads, load_path  # noqa: E402
from merlin.serving.cosmos3_nano.neuron import driver as D  # noqa: E402
from merlin.serving.cosmos3_nano.neuron import engine as E  # noqa: E402
from merlin.serving.cosmos3_nano.tests.test_reference_cpu import _inputs, _rand_sd, _rel  # noqa: E402


def _engine(cfg, src):
    e = E.TPEngine.__new__(E.TPEngine)
    e.cfg, e.rank, e.tp, e.log, e.dev = cfg, 0, 1, lambda *a: None, torch.device("cpu")
    e.L = cfg.num_hidden_layers
    e.und_w = [load_path(src, cfg, i, UND, C.BF16) for i in range(e.L)]
    e.gen_w = [load_path(src, cfg, i, GEN, C.BF16) for i in range(e.L)]
    kw = dict(hd=cfg.head_dim, eps=cfg.rms_norm_eps, tp=1)
    e.und_g = partial(E.und_body, **kw)
    e.gen_gs = {False: partial(E.gen_body, **kw, q_chunk=None)}
    e.gen_small = (False, 1)
    e.in_g = E.in_body
    e.out_g = partial(E.out_body, eps=cfg.rms_norm_eps)
    e._load_heads(src)
    e.pred, e.und_kv, e.gen_geom, e.split_geom, e.split_w = None, OrderedDict(), {}, {}, []
    e._pend, e.in_bufs = deque(), OrderedDict()
    return e


class _Log(D.Driver):
    """Keeps what every gen call was given and returned."""

    def __init__(self, engine):
        super().__init__(engine, 1)
        self.gens = []

    def call(self, op, *args):
        out = super().call(op, *args)
        if op == "gen":
            self.gens.append((args, out))
        return out


def _model(device_heads: bool, seed=3):
    cfg = Cosmos3Config.tiny()
    src = Source(_rand_sd(cfg, seed))
    drv = _Log(_engine(cfg, src))
    bb = D.DeviceBackbone(drv)
    bb.device_heads = device_heads
    return cfg, Cosmos3Omni(cfg, load_heads(src, cfg), bb, cache_und=True), drv


def test_heads_stay_on_the_host_without_the_flag():
    assert D.DeviceBackbone(None).device_heads is E.GEN_ATTN_NKI


def test_device_heads_equal_host_heads():
    cfg, new, dn = _model(True)
    _, old, do = _model(False)
    kw = _inputs(cfg, sound=0, action=0)
    for k in range(3):  # three steps: tables sent, then held
        s = dict(kw, vision_tokens=[t + 0.1 * k for t in kw["vision_tokens"]])
        a, b = new(**s, return_dict=False), old(**s, return_dict=False)
        assert a[1] is None and a[2] is None and a[0][0].dtype == b[0][0].dtype
        assert _rel(a[0][0], b[0][0]) < 3e-3
        assert _rel(dn.gens[k][1], do.gens[k][1]) < 3e-3  # the hidden states of this very call
    assert len(dn.gens) == 3 and dn.engine.pred is None
    P = cfg.latent_patch_size ** 2 * cfg.latent_channel
    assert all(args[1].shape[1] == P + 1 for args, _ in dn.gens)  # patches, not hidden states
    assert [args[2] is not None for args, _ in dn.gens] == [True, False, False]


def test_input_tokens_equal_the_host_packing():
    cfg, new, dn = _model(True)
    _, old, do = _model(False)
    kw = _inputs(cfg, sound=0, action=0)  # a clean first frame, noisy later ones
    new(**kw), old(**kw)
    (_, rows, _, _, t_emb), (_, hidden, _, _) = dn.gens[0][0], do.gens[0][0]
    x = torch.cat([rows[:, :-1], torch.ones(len(rows), 1, dtype=C.BF16), rows[:, -1:]], 1)
    x = E.TPEngine._pad(x, len(rows) + 3)
    out = E.in_body(x, t_emb, *dn.engine.in_dev)
    assert _rel(out[:-3], hidden) < 1e-3 and not out[-3:].any()


def test_input_rows_equal_concat_and_pad():
    """Bit for bit, for N at, below and shrinking within one padded length, and without aliasing what was returned before."""
    e = E.TPEngine.__new__(E.TPEngine)
    e.dev, e.in_bufs = torch.device("cpu"), OrderedDict()
    threads, held = torch.get_num_threads(), []
    for k, (N, Nb) in enumerate([(16, 16), (12, 16), (12, 16), (9, 16), (15, 16), (5, 8), (9, 16)] + [(3, 20 + i) for i in range(6)]):
        x = torch.randn(N, 7, generator=torch.Generator().manual_seed(k)).to(C.BF16)
        kept = x.clone()
        want = e._pad(torch.cat([x[:, :6], torch.ones(N, 1, dtype=C.BF16), x[:, 6:]], 1), Nb)
        held.append((e._rows(x, Nb), want))
        assert torch.equal(x, kept)
    assert all(torch.equal(got, want) for got, want in held)
    assert len(e.in_bufs) == E.IN_BUFS and torch.get_num_threads() == threads


def test_tables_follow_the_position_ids_across_both_paths():
    cfg, new, dn = _model(True)
    _, old, do = _model(False)
    kw = _inputs(cfg, sound=0, action=0)
    ids = kw["position_ids"].clone()
    ids[0, kw["und_len"]:] += 5
    moved = dict(kw, position_ids=ids)
    for s, dev in ((kw, True), (moved, False), (kw, True), (kw, False), (kw, True), (moved, True), (moved, True)):
        new.backbone.device_heads = dev
        assert _rel(new(**s).sample[0], old(**s).sample[0]) < 3e-3
    assert [args[2] is not None for args, _ in dn.gens] == [True, True, True, True, True, True, False]


def test_sound_and_action_calls_keep_the_host_heads():
    cfg, new, dn = _model(True)
    _, old, _ = _model(False)
    for s, a in ((4, 0), (0, 3), (4, 3)):
        kw = _inputs(cfg, sound=s, action=a)
        for x, y in zip(new(**kw, return_dict=False), old(**kw, return_dict=False)):
            assert (x is None) == (y is None) and (x is None or torch.equal(x[0], y[0]))
    assert all(len(args) == 4 for args, _ in dn.gens)


def test_mixed_timesteps_keep_the_host_heads():
    cfg, new, dn = _model(True)
    _, old, _ = _model(False)
    kw = _inputs(cfg, T=3, sound=0, action=0)
    kw["vision_timesteps"][-1] = 12.0
    assert torch.equal(new(**kw).sample[0], old(**kw).sample[0])
    assert len(dn.gens[0][0]) == 4


@pytest.mark.parametrize("device_heads", [True, False])
def test_prediction_indexes_outside_the_gen_part_raise(device_heads):
    """Same errors with the heads on the device and on the host; the last text index must not wrap to a gen row."""
    cfg, m, drv = _model(device_heads)
    kw = _inputs(cfg, sound=0, action=0)
    good = kw["vision_mse_loss_indexes"]
    for bad, err in ((kw["und_len"] - 1, AssertionError), (kw["sequence_length"], IndexError)):
        idx = good.clone()
        idx[0] = bad
        with pytest.raises(err):
            m(**dict(kw, vision_mse_loss_indexes=idx))
    m(**kw)
    assert all((len(args) == 5) == device_heads for args, _ in drv.gens)  # the path under test ran


def test_head_check_stops_on_a_mismatch():
    cfg = Cosmos3Config.tiny()
    e = _engine(cfg, Source(_rand_sd(cfg, 3)))
    h = torch.randn(8, cfg.hidden_size).to(C.BF16)
    good = e.out_g(h, *e.out_dev)
    e._check("proj_out", good, e._out_host, h)
    e._checked.clear()
    with pytest.raises(RuntimeError):
        e._check("proj_out", good * 1.1, e._out_host, h)


@pytest.mark.parametrize("small,launches", [(E.GEN_SMALL, 1), (0, 3)])
def test_patch_calls_take_the_grouped_launch_when_small(monkeypatch, small, launches):
    """With the flag on, a call from patches runs its layers through ``gen_plan``: one launch per group when small, one
    per layer otherwise, with the heads on the device either way."""
    cfg, new, dn = _model(True)
    _, old, _ = _model(False)
    e, n = dn.engine, []

    def counted(f):
        return lambda *a: (n.append(1), f(*a))[1]

    kw = dict(hd=cfg.head_dim, eps=cfg.rms_norm_eps, tp=1, q_chunk=None)
    e.gen_grp_gs = {False: counted(partial(E.gen_group_body, **kw))}
    # Above GEN_SMALL the plan asks for the kernel; core.attend stands in for it here, on the same mask.
    e.gen_gs = {True: counted(lambda x, c, s, k, v, m, *w: E.gen_body(x, c, s, k, v, m[:, 0] == 0, *w, **kw))}
    e.gen_small = (False, e.L)
    pytest.importorskip("nki")  # the kernel's mask constant
    monkeypatch.setattr(E, "_GEN_ATTN", object())
    monkeypatch.setattr(E, "GEN_SMALL", small)
    args = _inputs(cfg, sound=0, action=0)
    out = new(**args).sample[0]
    assert len(n) == launches and len(dn.gens[0][0]) == 5
    monkeypatch.setattr(E, "_GEN_ATTN", None)
    assert _rel(out, old(**args).sample[0]) < 3e-3
