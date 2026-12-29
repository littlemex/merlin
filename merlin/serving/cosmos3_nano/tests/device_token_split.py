"""On the device (TP=4): the parts of a gen layer whose tokens are split over the ranks everywhere but in the attention
kernel (two all-to-alls), against today's parts (two all-reduces). Real weights of one layer, 93-frame shapes. Not a pytest file.

    COSMOS3_GEN_ATTN_NKI=1 COSMOS3_GEN_AR_BF16=1 python -m merlin.serving.cosmos3_nano.tests.device_token_split MODEL PORT [EVAL_DIR [shapes | kernel]]
"""

import statistics
import sys
import time
from collections import deque

N, UB, LAYER = 9472, 128, 18


def _main(rank, world, a):
    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc
    from libtorch_neuronx_lite.compile.native_backend import register

    from ..model import core as C
    from ..model.config import Cosmos3Config
    from ..model.weights import GEN, Source, load_path
    from ..neuron import engine as E

    if a[2]:
        sys.path.insert(0, a[2])
        import locfree

        locfree.apply()
    t00 = time.time()
    say = lambda *x: print(f"[{time.time() - t00:5.0f}s r{rank}]", *x, flush=True)  # noqa: E731
    log = say if rank == 0 else (lambda *x: None)
    BF = torch.bfloat16
    dev = torch.device("neuron:0")
    cfg = Cosmos3Config.from_json(a[0])
    hd, eps, n = cfg.head_dim, cfg.rms_norm_eps, N // world
    src = Source(a[0])
    host = [load_path(src, cfg, LAYER, GEN, BF, world, r) for r in range(world)]
    W = [C.PathW(*[t.to(dev) for t in w]) for w in host]  # four distinct shards in HBM
    full = {f: torch.cat([getattr(w, f) for w in host], 1 if f in ("wq", "wk", "wv", "wg", "wu") else 0).contiguous()
            for f in ("wq", "wk", "wv", "wo", "wg", "wu", "wd")}
    F = {f: t.to(dev) for f, t in full.items()}
    mine = W[rank]
    comp = lambda f: torch.compile(f, backend=register(), fullgraph=True, dynamic=False)  # noqa: E731
    a2a = lambda t: fc.all_to_all_single(t.contiguous(), None, None, dist.group.WORLD)  # noqa: E731
    norm = lambda x, w: C.rmsnorm(x, w, eps)  # noqa: E731
    silu = torch.nn.functional.silu

    def major(q, k, v, uk, uv):  # what the kernel reads
        kk, vv = torch.cat([uk, k], 0), torch.cat([uv, v], 0)
        m = kk.shape[0]
        return (q.reshape(q.shape[0], -1).t().contiguous(), kk.reshape(m, -1).t().contiguous(),
                vv.reshape(m, -1).contiguous())

    def exchange(q, k, v):  # per destination rank: own tokens' q, k, v [n, 1024 / 256 / 256] -> this rank's heads, all tokens
        y = a2a(torch.stack([torch.cat(p, 1) for p in zip(q, k, v)])).reshape(N, -1)
        return y[:, :1024], y[:, 1024:1280], y[:, 1280:]

    def x_qkv(q, k, v, uk, uv):
        q, k, v = exchange(q.split(1024, 1), k.split(256, 1), v.split(256, 1))
        return major(q, k.reshape(N, -1, hd), v.reshape(N, -1, hd), uk, uv)

    def back(oT):
        return a2a(oT.t().reshape(world, n, 1024))

    def x_o(oT):
        return back(oT).permute(1, 0, 2).reshape(n, -1).contiguous()

    def rope(q, k, v, cos, sin, qn, kn):
        q, k = (C.apply_rope(norm(t.reshape(N, -1, hd), w), cos, sin) for t, w in ((q, qn), (k, kn)))
        return q, k, v.reshape(N, -1, hd)

    def front_now(x, cos, sin, uk, uv, *w):
        return major(*C.project_qkv(x, C.PathW(*w), cos, sin, hd, eps), uk, uv)

    def front_4(x, cos, sin, uk, uv, ln1, qn, kn, *w):
        h = norm(x, ln1)
        return major(*rope(*exchange(*[[h @ t for t in w[4 * i:4 * i + 4]] for i in range(3)]), cos, sin, qn, kn), uk, uv)

    def front_full(x, cos, sin, uk, uv, ln1, qn, kn, wq, wk, wv):
        h = norm(x, ln1)
        q, k, v = exchange((h @ wq).split(1024, 1), (h @ wk).split(256, 1), (h @ wv).split(256, 1))
        return major(*rope(q, k, v, cos, sin, qn, kn), uk, uv)

    def finish_now(ar, x, oT, *w):
        return C.finish_layer(x, oT.t(), C.PathW(*w), eps, ar)

    total = lambda ts: sum(t.to(torch.float32) for t in ts).to(BF)  # noqa: E731

    def finish_4(o, x, ln2, *w):  # o [4, n, 1024] by rank of its heads
        wo, wg, wu, wd = (w[4 * i:4 * i + 4] for i in range(4))
        x = x + total([o[r] @ wo[r] for r in range(4)])
        h = norm(x, ln2)
        return x + total([(silu(h @ wg[r]) * (h @ wu[r])) @ wd[r] for r in range(4)])

    def finish_full(o, x, ln2, wo, wg, wu, wd):
        x = x + o.permute(1, 0, 2).reshape(n, -1) @ wo
        h = norm(x, ln2)
        return x + (silu(h @ wg) * (h @ wu)) @ wd

    g = torch.Generator().manual_seed(0)  # the same on every rank
    rnd = lambda *s: torch.randn(*s, generator=g).to(BF)  # noqa: E731
    X, OT = rnd(N, 4096), rnd(N, 4096)
    ang = torch.rand(N, hd // 2, generator=g) * 6.28
    cos, sin = (torch.cat([t, t], 1).to(BF) for t in (ang.cos(), ang.sin()))
    uk, uv = rnd(UB, 2, hd), rnd(UB, 2, hd)
    Q, K, V = rnd(N, 4096), rnd(N, 1024), rnd(N, 1024)
    own = slice(rank * n, (rank + 1) * n)
    d = lambda t: t.contiguous().to(dev)  # noqa: E731
    geo = [d(cos), d(sin), d(uk), d(uv)]
    x_all, x_own, oT = d(X), d(X[own]), d(OT[:, 1024 * rank:1024 * (rank + 1)].t())
    four = lambda *fs: [getattr(W[r], f) for f in fs for r in range(4)]  # noqa: E731
    o4 = d(OT[own].reshape(n, 4, 1024).permute(1, 0, 2))
    cases = {
        "a2a_qkv": (x_qkv, [d(Q[own]), d(K[own]), d(V[own]), geo[2], geo[3]]),
        "a2a_qkv_noexch": (lambda q, k, v, uk, uv: major(q, k.reshape(N, -1, hd), v.reshape(N, -1, hd), uk, uv),
                           [d(Q[:, :1024]), d(K[:, :256]), d(V[:, :256]), geo[2], geo[3]]),
        "a2a_o": (x_o, [oT]),
        "allreduce": (E._ar_native, [x_all]),
        "front_now": (front_now, [x_all, *geo, *mine]),
        "front_4": (front_4, [x_own, *geo, mine.ln1, mine.qn, mine.kn, *four("wq", "wk", "wv")]),
        "front_full": (front_full, [x_own, *geo, mine.ln1, mine.qn, mine.kn, F["wq"], F["wk"], F["wv"]]),
        "finish_now": (lambda *y: finish_now(E._ar_native, *y), [x_all, oT, *mine]),
        "finish_4_noexch": (finish_4, [o4, x_own, mine.ln2, *four("wo", "wg", "wu", "wd")]),
        "finish_4": (lambda oT, *y: finish_4(back(oT), *y), [oT, x_own, mine.ln2, *four("wo", "wg", "wu", "wd")]),
        "finish_full": (lambda oT, *y: finish_full(back(oT), *y), [oT, x_own, mine.ln2, F["wo"], F["wg"], F["wu"], F["wd"]]),
    }
    if a[3] == "shapes":
        # matmul shapes: h [n, 4096], weights as four shards / one matrix, stored [in, out] or [out, in] ("T")
        T = {f: [d(getattr(w, f).t()) for w in host] for f in ("wo", "wg", "wu", "wd")}
        TF = {f: d(full[f].t()) for f in ("wo", "wg", "wu", "wd")}
        G4 = [d(rnd(n, 3072)) for _ in range(4)]
        GF = d(torch.cat([t.cpu() for t in G4], 1))
        s4 = lambda *fs: [t for f in fs for t in T[f]]  # noqa: E731
        bsum = lambda ts: ts[0] + ts[1] + ts[2] + ts[3]  # noqa: E731

        def mlp_t(h, w):  # gate and up with the weights as rows, down as before; w: 4 wgT, 4 wuT, 4 wd
            hT = h.t().contiguous()
            return [(silu(w[r] @ hT) * (w[4 + r] @ hT)).t() @ w[8 + r] for r in range(4)]

        def mlp_tt(h, w):  # all three with the weights as rows
            hT = h.t().contiguous()
            return [w[8 + r] @ (silu(w[r] @ hT) * (w[4 + r] @ hT)) for r in range(4)]

        def fin(mlp, add):
            def f(oT, x, ln2, *w):
                o = back(oT)
                x = x + add([o[r] @ w[r] for r in range(4)])
                y = add(mlp(norm(x, ln2), w[4:]))
                return x + (y.t() if y.shape[0] != n else y)
            return f

        def mlp_4(h, w):
            return [(silu(h @ w[r]) * (h @ w[4 + r])) @ w[8 + r] for r in range(4)]

        cases = {
            "gate_now": (lambda h, a, b: silu(h @ a) * (h @ b), [x_all, mine.wg, mine.wu]),
            "gate_4": (lambda h, *w: tuple(silu(h @ w[r]) * (h @ w[4 + r]) for r in range(4)), [x_own, *four("wg", "wu")]),
            "gate_full": (lambda h, a, b: silu(h @ a) * (h @ b), [x_own, F["wg"], F["wu"]]),
            "gate_T4": (lambda h, *w: [(hT := h.t().contiguous())] and tuple(silu(w[r] @ hT) * (w[4 + r] @ hT) for r in range(4)),
                        [x_own, *s4("wg", "wu")]),
            "gate_Tfull": (lambda h, a, b: [(hT := h.t().contiguous())] and silu(a @ hT) * (b @ hT), [x_own, TF["wg"], TF["wu"]]),
            "down_now": (lambda g, w: g @ w, [d(rnd(N, 3072)), mine.wd]),
            "down_4": (lambda *w: total([w[r] @ w[4 + r] for r in range(4)]), [*G4, *four("wd")]),
            "down_4b": (lambda *w: bsum([w[r] @ w[4 + r] for r in range(4)]), [*G4, *four("wd")]),
            "down_full": (lambda g, w: g @ w, [GF, F["wd"]]),
            "down_T4b": (lambda *w: bsum([w[4 + r] @ w[r].t() for r in range(4)]), [*G4, *s4("wd")]),
            "down_Tfull": (lambda g, w: w @ g.t(), [GF, TF["wd"]]),
            "oproj_now": (lambda oT, w: oT.t() @ w, [oT, mine.wo]),
            "oproj_4b": (lambda o, *w: bsum([o[r] @ w[r] for r in range(4)]), [o4, *four("wo")]),
            "oproj_full": (lambda o, w: o.permute(1, 0, 2).reshape(n, -1) @ w, [o4, F["wo"]]),
            "finish_now": (lambda *y: finish_now(E._ar_native, *y), [x_all, oT, *mine]),
            "finish_4b": (fin(mlp_4, bsum), [oT, x_own, mine.ln2, *four("wo", "wg", "wu", "wd")]),
            "finish_T": (fin(mlp_t, bsum), [oT, x_own, mine.ln2, *four("wo"), *s4("wg", "wu"), *four("wd")]),
            "finish_TT": (fin(mlp_tt, bsum), [oT, x_own, mine.ln2, *four("wo"), *s4("wg", "wu", "wd")]),
        }
    if a[3] == "kernel":
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from ..neuron import mlp_nki

        mlp_k = wrap_nki(nki.jit(mlp_nki.mlp))[2]
        wm = d(mlp_nki.pack_mlp(full["wg"], full["wu"], full["wd"]))
        pack = [torch.cat([w.wq, w.wk, w.wv], 1) for w in host]
        P4, PF = [d(t) for t in pack], d(torch.cat(pack, 1))

        def recv(y, cos, sin, uk, uv, qn, kn):
            y = a2a(y).reshape(N, -1)
            return major(*rope(y[:, :1024], y[:, 1024:1280], y[:, 1280:], cos, sin, qn, kn), uk, uv)

        def front_p4(x, cos, sin, uk, uv, ln1, qn, kn, *w):
            h = norm(x, ln1)
            return recv(torch.stack([h @ t for t in w]), cos, sin, uk, uv, qn, kn)

        def front_pf(x, cos, sin, uk, uv, ln1, qn, kn, w):
            return recv((norm(x, ln1) @ w).reshape(n, 4, -1).permute(1, 0, 2), cos, sin, uk, uv, qn, kn)

        def mlp_part(x, ln2, wm):
            y = mlp_k(x.t().contiguous(), ln2, wm)
            return (y[0] + y[1]).t().contiguous()

        def o_part(oT, x, wo):
            return x + back(oT).permute(1, 0, 2).reshape(n, -1) @ wo

        cases = {
            "front_now": (front_now, [x_all, *geo, *mine]),
            "front_p4": (front_p4, [x_own, *geo, mine.ln1, mine.qn, mine.kn, *P4]),
            "front_pfull": (front_pf, [x_own, *geo, mine.ln1, mine.qn, mine.kn, PF]),
            "kernel": (lambda *y: mlp_k(*y), [d(X[own].t()), mine.ln2, wm]),
            "mlp_part": (mlp_part, [x_own, mine.ln2, wm]),
            "o_part": (o_part, [oT, x_own, F["wo"]]),
            "finish_now": (lambda *y: finish_now(E._ar_native, *y), [x_all, oT, *mine]),
            "finish_k": (lambda oT, x, wo, ln2, wm: mlp_part(o_part(oT, x, wo), ln2, wm), [oT, x_own, F["wo"], mine.ln2, wm]),
        }
    fail = []

    def chain(f, args, m):
        dist.all_reduce(torch.zeros(1))
        pend, t = deque(), time.perf_counter()
        for _ in range(m):
            pend.append(f(*args))
            if len(pend) > E.LAG:
                E.wait(pend.popleft())
        E.wait(pend[-1])
        return 1e3 * (time.perf_counter() - t)

    ref = {}
    for name, (f, args) in cases.items():
        t = time.time()
        fn = comp(f)
        try:
            out = fn(*args)
            E.wait(out)
        except Exception as e:  # every rank fails the same way in the compiler
            say(f"{name}: FAILED {type(e).__name__} {str(e)[:600]}")
            fail.append(name)
            continue
        warm = time.time() - t
        ms = [(chain(fn, args, 24) - chain(fn, args, 8)) / 16 for _ in range(7)]
        log(f"TIME {name}: median {statistics.median(ms):.3f} ms per launch, min {min(ms):.3f}, max {max(ms):.3f} (warm {warm:.0f}s)")
        out = [t.cpu() for t in (out if isinstance(out, (tuple, list)) else (out,))]
        rows = slice(0, 256)
        if name == "a2a_qkv":
            want = major(Q[:, 1024 * rank:1024 * (rank + 1)], K[:, 256 * rank:256 * (rank + 1)].reshape(N, -1, hd),
                         V[:, 256 * rank:256 * (rank + 1)].reshape(N, -1, hd), uk, uv)
            ok = all(torch.equal(p, q) for p, q in zip(out, want))
        elif name == "a2a_o":
            ok = torch.equal(out[0], OT[own])
        elif name.startswith("front"):
            if name == "front_now":
                ref["front"] = [t.float() for t in C.project_qkv(X.float(), C.PathW(*[t.float() for t in host[rank]]), cos.float(),
                                                                sin.float(), hd, eps)]
            q, k, v = ref["front"]
            want = major(q, k, v, uk.float(), uv.float())
            err = [float((p.float() - q).norm() / q.norm()) for p, q in zip(out, want)]
            ok = max(err) < 1e-2
            say(f"{name}: error against FP32 {[f'{e:.2e}' for e in err]}")
        elif name.startswith("finish"):
            fw = {f: t.float() for f, t in full.items()}
            x = X[own][rows].float()
            x = x + OT[own][rows].float() @ fw["wo"]
            h = C.rmsnorm(x, host[0].ln2.float(), eps)
            want = x + (silu(h @ fw["wg"]) * (h @ fw["wu"])) @ fw["wd"]
            got = (out[0][own] if name == "finish_now" else out[0])[rows].float()
            err = float((got - want).norm() / want.norm())
            ok = err < 1e-2
            say(f"{name}: error against FP32 {err:.2e}")
        else:
            ok = True
        say(f"{name}: values {'ok' if ok else 'WRONG'}")
        if not ok:
            fail.append(name)
    if fail:
        raise SystemExit(f"FAILED: {fail}")
    say("OK")


if __name__ == "__main__":
    from ..neuron.launch import spawn

    argv = sys.argv[1:]
    sys.exit(spawn(_main, [0, 1, 2, 3], int(argv[1]), [argv[0], None, argv[2] if len(argv) > 2 else "", argv[3] if len(argv) > 3 else ""]))
