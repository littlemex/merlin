"""The token-split gen layer: its parts against ``core`` with the ranks emulated on the CPU, and its MLP kernel in the NKI simulator."""

from __future__ import annotations

import importlib
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nki")  # mlp_nki.py needs it, for its packing helpers too

from merlin.serving.cosmos3_nano.model import core as C  # noqa: E402
from merlin.serving.cosmos3_nano.neuron import engine as E  # noqa: E402
from merlin.serving.cosmos3_nano.neuron.mlp_nki import pack_mlp, unpack_mlp  # noqa: E402

BF16 = torch.bfloat16
H, F, TP, HD, NQ, NKV = 256, 1024, 4, 32, 8, 4  # NQ, NKV: heads over all ranks
sim = pytest.mark.skipif(os.environ.get("NKI_SIMULATOR") != "1", reason="needs NKI_SIMULATOR=1")


def _weights(dtype=torch.float32):
    g = torch.Generator().manual_seed(0)
    r = lambda *s: (torch.randn(*s, generator=g) * 0.05).to(dtype)  # noqa: E731
    return C.PathW(r(H) + 1, r(H, NQ * HD), r(H, NKV * HD), r(H, NKV * HD), r(HD) + 1, r(HD) + 1, r(NQ * HD, H), r(H) + 1,
                   r(H, F), r(H, F), r(F, H))


def _shard(w, r):
    col = lambda t: t.chunk(TP, 1)[r]  # noqa: E731
    return w._replace(wq=col(w.wq), wk=col(w.wk), wv=col(w.wv), wo=w.wo.chunk(TP, 0)[r], wg=col(w.wg), wu=col(w.wu),
                      wd=w.wd.chunk(TP, 0)[r])


def test_pack_mlp():
    w = _weights()
    wm = pack_mlp(w.wg, w.wu, w.wd)
    assert all(torch.equal(a, b) for a, b in zip(unpack_mlp(wm), (w.wg, w.wu, w.wd)))
    # row 128 f + p, column 128 k + j of the gate part = wg[128 k + p, 128 f + j]
    assert wm[128 * 3 + 5, 128 + 7] == w.wg[128 + 5, 128 * 3 + 7]


def test_four_ranks_give_the_unsplit_layer(monkeypatch):
    w, N = _weights(), 64
    g = torch.Generator().manual_seed(1)
    x, o = torch.randn(N, H, generator=g), torch.randn(N, NQ * HD, generator=g)
    ang = torch.rand(N, HD // 2, generator=g).repeat(1, 2)
    cos, sin = ang.cos(), ang.sin()
    sw = E.SplitW.of([_shard(w, r) for r in range(TP)])
    p = []
    for t, c, s in zip(x.chunk(TP), cos.chunk(TP), sin.chunk(TP)):
        q, k, v = E.split_project(t, sw, NKV * HD, 1e-6)
        p.append((E.norm_rope(q, sw.qn, c, s, 1e-6), E.norm_rope(k, sw.kn, c, s, 1e-6), v))
    want = C.project_qkv(x, w, cos, sin, HD, 1e-6)
    assert all(torch.allclose(torch.cat(a).reshape(b.shape), b, atol=1e-5) for a, b in zip(zip(*p), want))

    def mlp(xT, ln2, wm):  # the kernel's contract
        h = xT.t()
        return torch.stack([0 * xT, C.mlp(C.rmsnorm(h, ln2, 1e-6), C.PathW(*[None] * 8, *unpack_mlp(wm))).t()])

    monkeypatch.setattr(E, "_GEN_MLP", mlp)
    y = torch.cat([E.split_finish(p, b, sw) for p, b in zip(x.chunk(TP), o.chunk(TP))])
    assert torch.allclose(y, C.finish_layer(x, o, w, 1e-6, None), atol=1e-4)


def _kernel():
    nki = pytest.importorskip("nki")
    hop = pytest.importorskip("libtorch_neuronx_lite.nki.nki_hop")
    from merlin.serving.cosmos3_nano.neuron import mlp_nki

    return hop.wrap_nki(nki.jit(mlp_nki.mlp))[2]


@sim
@pytest.mark.parametrize("n", [64, 512, 832])
def test_mlp_kernel(n, monkeypatch):
    w = _weights(BF16)
    x = (3 * torch.randn(n, H, generator=torch.Generator().manual_seed(n))).to(BF16)
    monkeypatch.setattr(E, "_GEN_MLP", _kernel())
    y = E.split_mlp(x, w.ln2, pack_mlp(w.wg, w.wu, w.wd)).float()
    d = C.mlp(C.rmsnorm(x.float(), w.ln2.float(), 1e-6), C.PathW(*[t.float() for t in w]))
    assert float((y - d).norm() / d.norm()) < 1e-2


def _fp8(w, a_max=None):
    from merlin.serving.cosmos3_nano.neuron.mlp_fp8_nki import quantize

    x = (3 * torch.randn(256, H, generator=torch.Generator().manual_seed(5))).float()
    h = C.rmsnorm(x, w.ln2.float(), 1e-6)
    a = torch.nn.functional.silu(h @ w.wg.float()) * (h @ w.wu.float())
    return quantize(w.ln2, w.wg, w.wu, w.wd, (a_max or float(a.abs().max())) / 448)


def test_pack_fp8_mlp():
    from merlin.serving.cosmos3_nano.neuron.mlp_fp8_nki import pack, unpack

    w = [(t * 100).to(torch.int8).view(torch.uint8) for t in (_weights().wg, _weights().wu, _weights().wd)]
    wm = pack(*w)
    assert wm.shape == (F, 3 * H) and all(torch.equal(a, b) for a, b in zip(unpack(wm), w))
    up, down = wm.reshape(-1)[:2 * F * H].reshape(F, 2 * H), wm.reshape(-1)[2 * F * H:].reshape(H, F)
    assert up[128 * 3 + 5, H + 128 + 7] == w[1][128 + 5, 128 * 3 + 7] and down[128 + 5, 128 * 6 + 7] == w[2][128 * 6 + 5, 128 + 7]


def test_fp8_mlp_host():
    """The quantized arithmetic is close to FP32, uses only values Trainium's e4m3 has, and its input cannot overflow."""
    from merlin.serving.cosmos3_nano.neuron.mlp_fp8_nki import host_mlp

    w = _weights(BF16)
    q = _fp8(w)
    assert q[1].dtype == torch.uint8 and ((q[1] & 127) <= 0x77).all()  # 0x77: 240
    x = (3 * torch.randn(64, H, generator=torch.Generator().manual_seed(1))).to(BF16)
    d = C.mlp(C.rmsnorm(x.float(), w.ln2.float(), 1e-6), C.PathW(*[t.float() for t in w]))
    assert float((host_mlp(x, *q) - d).norm() / d.norm()) < 8e-2  # six roundings to three mantissa bits, random data
    peak = torch.zeros(1, H)
    k = int(w.ln2.abs().argmax())
    peak[0, k] = 100.0
    h = peak * torch.rsqrt(peak.pow(2).mean() + 1e-6) * q[0]
    assert 230 < float(h.abs().max()) < 240


@sim
@pytest.mark.parametrize("n,a_max", [(64, None), (512, None), (836, None), (836, 0.02)])  # the last: many values at the clamp
def test_fp8_mlp_kernel(n, a_max, monkeypatch):
    from merlin.serving.cosmos3_nano.neuron.mlp_fp8_nki import host_mlp

    q = _fp8(_weights(BF16), a_max)
    x = (3 * torch.randn(n, H, generator=torch.Generator().manual_seed(n))).to(BF16)
    x[3] = 0
    x[3, 7] = 50.0  # one large value: the largest h there can be
    monkeypatch.setattr(E, "_GEN_MLP8", E._make_mlp8())
    res = torch.randn(n, H, generator=torch.Generator().manual_seed(9))
    y, d = E._GEN_MLP8(x.t().contiguous(), res.t().contiguous(), *q), host_mlp(x, *q)
    assert y.dtype == torch.float32
    y = y.t() - res
    assert float((y - d).norm() / d.norm()) < 1e-2
    assert float((y[3] - d[3]).norm() / d[3].norm()) < 1e-2


@sim
@pytest.mark.parametrize("n", [836, 1028, 1540])  # one group with a short pass; one pass, then such a group; two groups
def test_fp8_mlp_kernel_groups_passes_exactly(n):
    """Two passes per weight load give bit for bit what a call for each pass gives."""
    q = _fp8(_weights(BF16))
    g = torch.Generator().manual_seed(n)
    x, res = (3 * torch.randn(H, n, generator=g)).to(BF16), torch.randn(H, n, generator=g)
    k = E._make_mlp8()
    alone = [k(x[:, i:i + 512].contiguous(), res[:, i:i + 512].contiguous(), *q) for i in range(0, n, 512)]
    assert torch.equal(k(x, res, *q), torch.cat(alone, 1))


def _host_linear(xT, by, w, s):  # linear_fp8_nki.linear's contract
    from merlin.serving.cosmos3_nano.model.fp8 import FP8, matmul_x8
    from merlin.serving.cosmos3_nano.neuron.linear_fp8_nki import unpack_linear

    x, norm = xT.t().float(), by.dim() == 1
    r = torch.rsqrt(x.pow(2).mean(1, keepdim=True) + 1e-6) if norm else 1.0
    y = (matmul_x8(x * by.float() if norm else x, unpack_linear(w).view(FP8), s) * r).t().contiguous().to(BF16)
    return (y[:x.shape[1]], y[x.shape[1]:]) if norm else (by + y, (by + y).to(BF16))


def test_fp8_layer_is_close_to_fp32(monkeypatch):
    """``gen_split_body`` with all seven layers in FP8, the kernels replaced by their host forms, one rank."""
    from merlin.serving.cosmos3_nano.neuron.mlp_fp8_nki import host_mlp

    w, n, S = _weights(BF16), 64, 16
    g = torch.Generator().manual_seed(1)
    x, uk, uv = torch.randn(n, H, generator=g), torch.randn(S, NKV * HD, generator=g), torch.randn(S, NKV * HD, generator=g)
    ang = torch.rand(n, HD // 2, generator=g).repeat(1, 2)
    cos, sin = ang.cos(), ang.sin()
    wf = C.PathW(*[t.float() for t in w])
    h = C.rmsnorm(x, wf.ln2, 1e-6)
    a = torch.nn.functional.silu(h @ wf.wg) * (h @ wf.wu)
    sw = E.SplitW.of([_shard(w, r) for r in range(TP)], float(a.abs().max()) / 448)
    assert sw.wqkv.dtype == sw.wo.dtype == torch.uint8 and sw.so is not None

    def attn(qT, kT, v, kmask, qmask, cosT, sinT, qn):
        q = C.apply_rope(C.rmsnorm(qT.t().reshape(n, NQ, HD), qn.float(), 1e-6), cosT.t(), sinT.t())
        return C.attend(q, kT.t().reshape(-1, NKV, HD), v.reshape(-1, NKV, HD), None).t().contiguous(), torch.ones(1)

    monkeypatch.setattr(E, "_gather", lambda t: t)
    monkeypatch.setattr(E, "_GEN_ATTN_OWN", attn)
    monkeypatch.setattr(E, "_GEN_LIN8", _host_linear)
    monkeypatch.setattr(E, "_GEN_MLP8", lambda xT, res, ln, wm, sm: res + host_mlp(xT.t(), ln, wm, sm).t())
    y, den = E.gen_split_body(E.stream_in_body(x), torch.zeros(3), cos, sin, uk, uv, None, None, cos.t(), sin.t(), *[t for t in sw if t is not None], hd=HD, eps=1e-6, tp=1)
    assert y.dtype == torch.float32 and torch.equal(E.stream_out_body(y), y.t().to(BF16))
    y = y.t()
    ref = C.gen_layer(x, wf, cos, sin, HD, 1e-6, uk.reshape(S, NKV, HD), uv.reshape(S, NKV, HD))
    assert den.tolist() == [0, 0, 1] and float(((y - x) - (ref - x)).norm() / (ref - x).norm()) < 8e-2


def test_fp8_projection_self_test(monkeypatch):
    sw = E.SplitW.of([_shard(_weights(BF16), r) for r in range(TP)], 1.0)
    run = lambda: E.linear8_self_test(lambda f: f, torch.device("cpu"), 0, 64, sw, 1e-6)  # noqa: E731
    monkeypatch.setattr(E, "_GEN_LIN8", _host_linear)
    assert run() < 1e-2
    monkeypatch.setattr(E, "_GEN_LIN8", lambda *a: tuple(t * 1.05 for t in _host_linear(*a)))
    with pytest.raises(RuntimeError, match="self-test failed"):
        run()


@sim
def test_self_test(monkeypatch):
    w = _weights(BF16)
    fn, wm = _kernel(), pack_mlp(w.wg, w.wu, w.wd)
    monkeypatch.setattr(E, "_gather", lambda t: t)  # one rank
    run = lambda: E.split_self_test(lambda f: f, torch.device("cpu"), 0, 1, 256, 64, w.ln2, wm, 1e-6)  # noqa: E731
    monkeypatch.setattr(E, "_GEN_MLP", fn)
    assert run() < 1e-2
    monkeypatch.setattr(E, "_GEN_MLP", lambda *a: fn(*a) * 1.05)
    with pytest.raises(RuntimeError, match="MLP kernel"):
        run()
    monkeypatch.setattr(E, "_GEN_MLP", fn)
    monkeypatch.setattr(E, "_gather", lambda t: t.flip(1))
    with pytest.raises(RuntimeError, match="all-gather"):
        run()


def test_und_heads_of_all_ranks(monkeypatch):
    k, v = torch.randn(16, NKV, HD), torch.randn(16, NKV, HD)
    sent = [torch.stack([t.chunk(TP, 1)[r].reshape(16, -1) for t in (k, v)])[None] for r in range(TP)]
    monkeypatch.setattr(E, "_gather", lambda t: torch.cat(sent) if torch.equal(t, sent[2]) else None)
    got = E.und_all_body(k.chunk(TP, 1)[2], v.chunk(TP, 1)[2], tp=TP, S=16)
    assert torch.equal(got[0], k.reshape(16, -1)) and torch.equal(got[1], v.reshape(16, -1))
    monkeypatch.setattr(E, "_gather", lambda t: t)  # one rank; fewer and more rows than the prompt's bucket
    for S in (12, 20):
        got = E.und_all_body(k, v, tp=1, S=S)
        for a, b in zip(got, (k, v)):
            m = min(S, 16)
            assert a.shape == (S, NKV * HD) and torch.equal(a[:m], b[:m].reshape(m, -1)) and not a[m:].any()


@pytest.mark.parametrize("N,U", [(9360, 76), (2050, 130)])
def test_split_geometry(N, U, monkeypatch):
    pytest.importorskip("merlin.serving.cosmos3_nano.neuron.gen_attn_nki")
    monkeypatch.setattr(E, "_gather", lambda t: torch.cat([t] * TP))
    Ub, Nb = E.bucket(U, E.UND_BUCKETS), E.bucket(N, E.GEN_BUCKETS, E.GEN_ALIGN, E.GEN_MAX)
    kv = [tuple(torch.randn(Ub, 1, HD) for _ in range(2)) for _ in range(2)]
    cos = E.TPEngine._pad(torch.randn(N, HD), Nb, 1.0)
    n, S = E.split_lengths(N, U, TP)
    seen = []
    for rank in range(TP):
        e = object.__new__(E.TPEngine)
        e.__dict__.update(dev=torch.device("cpu"), L=2, tp=TP, rank=rank, und_kv={"u": (kv, U, Ub)}, und_all_gs={}, _comp=lambda f: f,
                          _throttle=lambda t: t)
        (cs, _), (qm, cT, _), kvs, km = e._split_geometry("u", cos, cos, N)
        assert torch.equal(cs, cos[rank * n:(rank + 1) * n]) and torch.equal(cT, cs.t()) and torch.equal(qm, km[S + rank * n:S + (rank + 1) * n])
        assert km.shape == (S + TP * n, 1) and all(t.shape == (S, TP * HD) for pair in kvs for t in pair)
        seen.append(qm[:, 0] == 0)
    real = km[:, 0] == 0
    assert real[:U].all() and not real[U:S].any() and torch.equal(torch.cat(seen), torch.arange(TP * n) < N)


def test_split_lengths():
    assert E.split_lengths(9360, 76, 4) == E.split_lengths(9360, 63, 4) == (2340, 112)
    for N in (*range(2049, 2100), 9345, 9359, 9361, 9472, 16384):
        for U in (1, 63, 112, 113, 128, 129, 2048):
            n, S = E.split_lengths(N, U, TP)
            assert n % 4 == 0 and 0 <= TP * n - N < 16 and (S + TP * n) % 128 == 0 and 0 <= S - U < 128
            assert TP * n <= E.bucket(N, E.GEN_BUCKETS, E.GEN_ALIGN, E.GEN_MAX)


@pytest.mark.parametrize("own3", [False, True])
def test_own_test_rows_at_every_length(own3):
    """The last block keeps real rows, and the peaked key is a real generated one outside the kernel's sample."""
    for n in range(516, 4097, 4):
        first = -(TP * n) % 128 or 128
        for S in range(first, 2048 + 128, 128):
            pad, tail, key, sample = E.own_test_rows(n, S, TP, own3)
            N = TP * n
            stride = N // 128 if own3 else min(32, N // 128)
            assert 0 < pad <= 100 and tail.start == (n - 1) // 512 * 512 and tail.start < tail.stop == n - pad
            assert -(-S // 128) * 128 <= key < S + N - 100  # past the tiles that hold the prompt
            at = [S + min(a, N - 128 * stride) for a in ([0] if own3 else range(0, N, 128 * stride))]
            assert key not in sample and len(sample) >= (240 if own3 else 256)  # own3's window has a few keys in common with the prompt tiles
            assert not any(a <= key < a + 128 * stride and (key - a) % stride == 0 for a in at)


@sim
@pytest.mark.parametrize("n,S", [(708, 112), (516, 112), (564, 48)])  # last blocks of 196, 4 and 52 queries
@pytest.mark.parametrize("name", ["gen_attn_own_nki", "gen_attn_own2_nki", "gen_attn_own3_nki"])
def test_own_attention_self_test(n, S, name, monkeypatch):
    nki = pytest.importorskip("nki")
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    fn = wrap_nki(nki.jit(importlib.import_module("merlin.serving.cosmos3_nano.neuron." + name).gen_attn))[2]
    run = lambda: E.gen_attn_own_self_test(lambda f: f, torch.device("cpu"), 8, 2, 128, n, 4, S, 1e-6)  # noqa: E731
    monkeypatch.setattr(E, "_GEN_ATTN_OWN", fn)
    assert run() < 2e-2
    for broken in (lambda *a: (fn(*a)[0] * 1.05, fn(*a)[1]), lambda *a: (fn(*a)[0], fn(*a)[1].clamp(max=1.0))):
        monkeypatch.setattr(E, "_GEN_ATTN_OWN", broken)
        with pytest.raises(RuntimeError, match="self-test failed"):
            run()


@sim
def test_fp8_self_test(monkeypatch):
    lnh, wm, sm = _fp8(_weights(BF16))
    fn = E._make_mlp8()
    monkeypatch.setattr(E, "_gather", lambda t: t)  # one rank
    run = lambda: E.split_self_test(lambda f: f, torch.device("cpu"), 0, 1, 256, 64, lnh, wm, 1e-6, sm)  # noqa: E731
    monkeypatch.setattr(E, "_GEN_MLP8", fn)
    assert run() < 1e-2
    monkeypatch.setattr(E, "_GEN_MLP8", lambda *a: fn(*a) * 1.05)
    with pytest.raises(RuntimeError, match="MLP kernel"):
        run()
