"""CPU checks of the Neuron engine's graph bodies (tp=1, no collectives): bucket padding, key masks, KV cache."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.cosmos3_nano.model import core as C  # noqa: E402
from merlin.serving.cosmos3_nano.model.config import Cosmos3Config  # noqa: E402
from merlin.serving.cosmos3_nano.model.weights import GEN, UND, Source, load_path  # noqa: E402
from merlin.serving.cosmos3_nano.neuron import engine as E  # noqa: E402
from merlin.serving.cosmos3_nano.tests.test_reference_cpu import _rand_sd, _rel  # noqa: E402

F32 = torch.float32


def _setup(seed=0):
    cfg = Cosmos3Config.tiny()
    src = Source(_rand_sd(cfg, seed))
    und = load_path(src, cfg, 0, UND, F32)
    gen = load_path(src, cfg, 0, GEN, F32)
    return cfg, und, gen


def _rope(cfg, n, off=0):
    return C.mrope_cos_sin(torch.arange(off, off + n), cfg.head_dim, cfg.rope_theta, cfg.rope_axes_dim, F32)


def _pad(t, n, v=0.0):
    return E.TPEngine._pad(t, n, v)


def test_bucket():
    assert E.bucket(1, (4, 8)) == 4 and E.bucket(5, (4, 8)) == 8
    with pytest.raises(ValueError):
        E.bucket(9, (4, 8))
    assert E.bucket(9360, (128, 2048), 256, 16384) == 9472
    with pytest.raises(ValueError):
        E.bucket(16385, (128, 2048), 256, 16384)
    assert E.bucket(22080, E.GEN_BUCKETS, E.GEN_ALIGN, E.GEN_MAX_NKI) == 22272  # 720p x 93 frames, kernel only


def test_und_body_padded_rows_do_not_change_real_rows():
    cfg, und, _ = _setup()
    kw = dict(hd=cfg.head_dim, eps=cfg.rms_norm_eps, tp=1)
    x = torch.randn(7, cfg.hidden_size)
    cos, sin = _rope(cfg, 7)
    ref, kr, vr = E.und_body(x, cos, sin, *und, **kw)
    xo, k, v = E.und_body(_pad(x, 16), _pad(cos, 16, 1.0), _pad(sin, 16), *und, **kw)
    assert _rel(xo[:7], ref) < 1e-6 and _rel(k[:7], kr) < 1e-6 and _rel(v[:7], vr) < 1e-6


@pytest.mark.parametrize("q_chunk", [None, 4])
def test_gen_body_masks_padding(q_chunk):
    cfg, und, gen = _setup(1)
    kw = dict(hd=cfg.head_dim, eps=cfg.rms_norm_eps, tp=1)
    U, Ub, N, Nb = 5, 8, 6, 8
    xu = torch.randn(U, cfg.hidden_size)
    cu, su = _rope(cfg, U)
    _, ku, vu = E.und_body(xu, cu, su, *und, **kw)
    xg = torch.randn(N, cfg.hidden_size)
    cg, sg = _rope(cfg, N, U)
    ref = C.gen_layer(xg, gen, cg, sg, cfg.head_dim, cfg.rms_norm_eps, ku, vu)
    _, kup, vup = E.und_body(_pad(xu, Ub), _pad(cu, Ub, 1.0), _pad(su, Ub), *und, **kw)
    m = torch.zeros(Ub + Nb, dtype=torch.bool)
    m[:U] = True
    m[Ub:Ub + N] = True
    out = E.gen_body(_pad(xg, Nb), _pad(cg, Nb, 1.0), _pad(sg, Nb), kup, vup, m, *gen, **kw, q_chunk=q_chunk)
    assert _rel(out[:N], ref) < 1e-6


def test_dec_body_kv_cache_matches_prefill():
    """Prefill (und_body + kv_write) then one-token dec_body steps == a full causal pass."""
    cfg, und, _ = _setup(2)
    kw = dict(hd=cfg.head_dim, eps=cfg.rms_norm_eps, tp=1)
    T, P, ctx = 9, 5, 16
    x = torch.randn(T, cfg.hidden_size)
    cos, sin = _rope(cfg, T)
    ref, _, _ = E.und_body(x, cos, sin, *und, **kw)
    nkv = cfg.num_key_value_heads
    kc = torch.zeros(ctx, nkv, cfg.head_dim)
    vc = torch.zeros(ctx, nkv, cfg.head_dim)
    _, k, v = E.und_body(_pad(x[:P], 8), _pad(cos[:P], 8, 1.0), _pad(sin[:P], 8), *und, **kw)
    E.kv_write_body(kc, vc, k, v)  # writes padded rows 5..7 too; decode overwrites them before reading
    outs = []
    for p in range(P, T):
        outs.append(E.dec_body(x[p:p + 1], cos[p:p + 1], sin[p:p + 1], torch.tensor([p]), kc, vc, *und, **kw))
    assert _rel(torch.cat(outs), ref[P:]) < 1e-5


def test_head_body_tp1():
    cfg, _, _ = _setup()
    h = torch.randn(3, cfg.hidden_size)
    nw = torch.rand(cfg.hidden_size) + 0.5
    lm = torch.randn(cfg.hidden_size, cfg.vocab_size)
    out = E.head_body(h, torch.tensor([2]), nw, lm, eps=cfg.rms_norm_eps, tp=1)
    assert out.shape == (1, cfg.vocab_size)
    assert _rel(out[0], C.rmsnorm(h[2:3], nw, cfg.rms_norm_eps)[0] @ lm) < 1e-6


def test_dec_group_body_equals_sequential_layers():
    cfg = Cosmos3Config.tiny()
    src = Source(_rand_sd(cfg, 4))
    kw = dict(hd=cfg.head_dim, eps=cfg.rms_norm_eps, tp=1)
    ws = [load_path(src, cfg, i, UND, F32) for i in range(3)]
    ctx, nkv = 8, cfg.num_key_value_heads
    caches = [(torch.randn(ctx, nkv, cfg.head_dim), torch.randn(ctx, nkv, cfg.head_dim)) for _ in range(3)]
    caches2 = [(k.clone(), v.clone()) for k, v in caches]
    x = torch.randn(1, cfg.hidden_size)
    cos, sin = _rope(cfg, 1, 5)
    pos = torch.tensor([5])
    ref = x
    for w, (kc, vc) in zip(ws, caches):
        ref = E.dec_body(ref, cos, sin, pos, kc, vc, *w, **kw)
    flat = [t for w, c in zip(ws, caches2) for t in (*c, *w)]
    out = E.dec_group_body(x, cos, sin, pos, *flat, **kw)
    assert torch.equal(out, ref)
    assert all(torch.equal(a[0], b[0]) for a, b in zip(caches, caches2))


def test_gen_group_body_equals_sequential_layers():
    cfg = Cosmos3Config.tiny()
    src = Source(_rand_sd(cfg, 5))
    kw = dict(hd=cfg.head_dim, eps=cfg.rms_norm_eps, tp=1, q_chunk=None)
    ws = [load_path(src, cfg, i, GEN, F32) for i in range(3)]
    Ub, Nb, nkv = 4, 8, cfg.num_key_value_heads
    kv = [(torch.randn(Ub, nkv, cfg.head_dim), torch.randn(Ub, nkv, cfg.head_dim)) for _ in ws]
    x = torch.randn(Nb, cfg.hidden_size)
    cos, sin = _rope(cfg, Nb, Ub)
    m = torch.ones(Ub + Nb, dtype=torch.bool)
    m[3] = m[-2:] = False
    ref = x
    for w, (k, v) in zip(ws, kv):
        ref = E.gen_body(ref, cos, sin, k, v, m, *w, **kw)
    out = E.gen_group_body(x, cos, sin, m, *[t for w, c in zip(ws, kv) for t in (*c, *w)], **kw)
    assert torch.equal(out, ref)


def test_gen_plan_groups_only_small_opt_in_calls():
    for nb in (128, 512, 1024, 9472):
        assert E.gen_plan(nb, 36, False) == (False, 1)  # no flag: today's path at every size
    for nb in (128, 512):
        assert E.gen_plan(nb, 36, True) == (E.GEN_SMALL_NKI, E.GEN_GROUP)
        assert E.gen_plan(nb, 36, True, True, 6) == (True, 6)
        assert E.gen_plan(nb, 2, True, False, 12) == (False, 1)  # layer count not a multiple of the group
    for nb in (1024, 9472):
        assert E.gen_plan(nb, 36, True) == (True, 1)


@pytest.mark.parametrize("nb,flag,want", [(8, True, "bf16"), (4, True, "fp32"), (8, False, "fp32")])
@pytest.mark.parametrize("group", [False, True])
def test_gen_all_reduce_dtype(monkeypatch, nb, flag, want, group):
    """Both all-reduces of a gen layer are BF16 only with the flag and above GEN_SMALL padded tokens."""
    used = []
    monkeypatch.setattr(E, "GEN_SMALL", 4)
    monkeypatch.setattr(E, "GEN_AR_BF16", flag)
    monkeypatch.setattr(E, "_ar", lambda t: used.append("fp32") or t)
    monkeypatch.setattr(E, "_ar_native", lambda t: used.append("bf16") or t)
    cfg, _, gen = _setup(6)
    nkv = cfg.num_key_value_heads
    ku, vu = torch.randn(4, nkv, cfg.head_dim), torch.randn(4, nkv, cfg.head_dim)
    x, rope, mask = torch.randn(nb, cfg.hidden_size), _rope(cfg, nb), torch.ones(4 + nb, dtype=torch.bool)
    kw = dict(hd=cfg.head_dim, eps=cfg.rms_norm_eps, tp=2, q_chunk=None)
    if group:
        E.gen_group_body(x, *rope, mask, ku, vu, *gen, **kw)
    else:
        E.gen_body(x, *rope, ku, vu, mask, *gen, **kw)
    assert used == [want, want]


@pytest.mark.parametrize("flag,want", [(True, "bf16"), (False, "fp32")])
def test_kernel_path_takes_the_same_all_reduce(monkeypatch, flag, want):
    used = []
    monkeypatch.setattr(E, "GEN_SMALL", 4)
    monkeypatch.setattr(E, "GEN_AR_BF16", flag)
    monkeypatch.setattr(E, "_ar", lambda t: used.append("fp32") or t)
    monkeypatch.setattr(E, "_ar_native", lambda t: used.append("bf16") or t)
    monkeypatch.setattr(E, "_GEN_ATTN", lambda q, k, v, bias: torch.zeros_like(q))
    cfg, _, gen = _setup(6)
    nb, nkv = 8, cfg.num_key_value_heads
    ku, vu = torch.randn(4, nkv, cfg.head_dim), torch.randn(4, nkv, cfg.head_dim)
    E.gen_body(torch.randn(nb, cfg.hidden_size), *_rope(cfg, nb), ku, vu, torch.zeros(4 + nb, 1), *gen, hd=cfg.head_dim,
               eps=cfg.rms_norm_eps, tp=2, q_chunk=None, nki=True)
    assert used == [want, want]


def test_all_reduce_threshold(monkeypatch):
    monkeypatch.setattr(E, "GEN_AR_BF16", True)
    assert E.gen_ar(512) is E._ar and E.gen_ar(1024) is E._ar_native  # 512 is a bucket, 1024 the next one
