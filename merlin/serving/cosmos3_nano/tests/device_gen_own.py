"""On the device (TP=4), real 93-frame calls: gen layers that gather K and V once (``engine.gen_split_body``) against the
previous token-split layers, which exchange q / k / v and o around the head-split kernel with two all-to-alls. Not a pytest file.

    COSMOS3_GEN_ATTN_NKI=1 COSMOS3_GEN_AR_BF16=1 python -m merlin.serving.cosmos3_nano.tests.device_gen_own MODEL CALLS.pt PORT EVAL_DIR [GATE_MS]

1. Layers 0, 30, 32 of the first call: time of both layers and error against FP32 (every 16th own token). Stops if the median
   saving is below GATE_MS (0.3).
2. Per call of CALLS.pt (bench/capture.py's format): whole-call times in turns, distance of both from the exact kernel's
   result, whether every rank holds the same bits, and the forced rerun with the exact kernel."""

import hashlib
import statistics
import sys
import time


def _main(rank, world, a):
    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc

    from ..model import core as C
    from ..neuron import engine as E
    from ..neuron.driver import DeviceBackbone, Driver, follow

    sys.path.insert(0, a[2])
    import locfree

    locfree.apply()
    # both layouts at the padded lengths; device_gen_lengths.py measures the real ones
    E.split_lengths = lambda N, U, tp: (E.bucket(N, E.GEN_BUCKETS, E.GEN_ALIGN, E.GEN_MAX) // tp, E.bucket(U, E.UND_BUCKETS))
    t0 = time.time()
    say = lambda *x: print(f"[{time.time() - t0:5.0f}s r{rank}]", *x, flush=True)  # noqa: E731
    log = say if rank == 0 else (lambda *x: None)
    eng = E.TPEngine(a[0], rank, world, log=log)
    cfg = eng.cfg
    hd, eps, kv1 = cfg.head_dim, cfg.rms_norm_eps, cfg.num_key_value_heads // world * cfg.head_dim
    q1 = cfg.num_attention_heads // world * hd

    # ---- the previous layer; its q / k / v weight has the columns of rank 0's heads (q, k, v) first, then rank 1's, ...
    a2a = lambda t: fc.all_to_all_single(t.contiguous(), None, None, dist.group.WORLD)  # noqa: E731

    def old_body(x, den, cos, sin, und_k, und_v, kmask, *w):
        w = E.SplitW(*w)
        n, N = x.shape[0], cos.shape[0]
        y = a2a((C.rmsnorm(x, w.ln1, eps) @ w.wqkv).reshape(n, world, -1).permute(1, 0, 2)).reshape(N, -1)
        q, k, v = (t.reshape(N, -1, hd) for t in (y[:, :q1], y[:, q1:q1 + kv1], y[:, q1 + kv1:]))
        q, k = C.apply_rope(C.rmsnorm(q, w.qn, eps), cos, sin), C.apply_rope(C.rmsnorm(k, w.kn, eps), cos, sin)
        oT, d = E.attn_nki(q, k, v, und_k, und_v, kmask, E._GEN_ATTN_SAMPLED)
        o = a2a(oT.t().reshape(world, n, -1))
        return E.split_finish(x, o.permute(1, 0, 2).reshape(n, -1), w), torch.cat([den[1:], d.amax().reshape(1)])

    old_g = eng._comp(old_body)
    old_w = []
    for w in eng.split_w:
        c = w.wqkv.cpu()
        q, k, v = c[:, :q1 * world], c[:, q1 * world:(q1 + kv1) * world], c[:, (q1 + kv1) * world:]
        cols = [t[:, r * m:(r + 1) * m] for r in range(world) for t, m in ((q, q1), (k, kv1), (v, kv1))]
        old_w.append(w._replace(wqkv=torch.cat(cols, 1).to(eng.dev)))

    calls, gen = [], eng.gen
    eng.gen = lambda *x: (calls.append(x), gen(*x))[1]
    if rank == 0:
        from ..model.reference import Cosmos3Omni
        from ..model.weights import Source, load_heads

        heads = load_heads(Source(a[0]), cfg, with_lm_head=False)
        fx = torch.load(a[1], weights_only=False)["calls"]
        gold = torch.load(a[1].replace(".pt", "_fp32.pt"), weights_only=False)
        drv = Driver(eng, world)
        try:  # the real calls through the driver, against the FP32 CPU reference
            m = Cosmos3Omni(cfg, heads, DeviceBackbone(drv), cache_und=True)
            for i, (kw, _) in enumerate(fx):
                out = m(**kw)
                out = (out[0][0] if isinstance(out, tuple) else out.sample[0]).float()
                say(f"CALL {i} one all-gather: error against FP32 {float((out - gold[i]).norm() / gold[i].norm()):.5f}")
        finally:
            drv.stop()
    else:
        follow(eng)
    failed = []
    if eng.reruns:
        failed.append("a real call was computed again")

    def layer_args(handle):
        kv, U, Ub = eng.und_kv[handle]
        _, cd, sd, md = eng.gen_geom[handle]
        cs, ss, qm, kv_all, _ = eng.split_geom[handle]
        return {False: (old_g, lambda i: (cd, sd, *kv[i], md, *old_w[i])), True: (eng.gen_split_g, lambda i: (cs, ss, *kv_all[i], md, qm, *eng.split_w[i]))}

    # ---- 1. one layer
    c = calls[0]
    N, ch, tok = c[1].shape[0], c[1].shape[1] - 1, slice(0, None, 16)
    Nb = E.bucket(N, E.GEN_BUCKETS, E.GEN_ALIGN, E.GEN_MAX)
    n = Nb // world
    own = slice(rank * n, (rank + 1) * n)
    rows = eng._pad(torch.cat([c[1][:, :ch], torch.ones(N, 1, dtype=E.BF16), c[1][:, ch:]], 1), Nb)
    x = eng.in_g(rows[own].contiguous().to(eng.dev), c[4].to(eng.dev), *eng.in_dev)
    fn = layer_args(c[0])
    kv, U, Ub = eng.und_kv[c[0]]
    _, cd, sd, md = eng.gen_geom[c[0]]
    cos, sin, keep = cd.cpu().float(), sd.cpu().float(), md.cpu()[:, 0] == 0
    saved = []

    def chain(f, args, m):
        dist.all_reduce(torch.zeros(1))
        pend, t = [], time.perf_counter()
        for _ in range(m):
            pend.append(f(x, eng.den0, *args)[0])
            if len(pend) > E.LAG:
                E.wait(pend.pop(0))
        E.wait(pend[-1])
        return 1e3 * (time.perf_counter() - t)

    def fp32(i):
        """The layer in FP32 on every 16th own token (real ones only)."""
        w = E.SplitW(*[t.cpu().float() for t in eng.split_w[i]])
        X = eng.gather_g(x).cpu().float()
        kw = kv1 * world
        h = C.rmsnorm(X, w.ln1, eps)
        k = C.apply_rope(C.rmsnorm((h @ w.wqkv[:, -2 * kw:-kw]).reshape(Nb, -1, hd), w.kn, eps), cos, sin)
        v = (h @ w.wqkv[:, -kw:]).reshape(Nb, -1, hd)
        q = C.apply_rope(C.rmsnorm((h[own][tok] @ w.wqkv[:, :-2 * kw]).reshape(-1, q1 * world // hd, hd), w.qn, eps), cos[own][tok], sin[own][tok])
        uk, uv = (t.cpu().float().reshape(Ub, -1, hd) for t in eng.split_geom[c[0]][3][i])
        o = C.attend(q, torch.cat([uk, k]), torch.cat([uv, v]), keep[None])
        y = X[own][tok] + o @ w.wo
        from ..neuron.mlp_nki import unpack_mlp

        return X[own][tok], y + C.mlp(C.rmsnorm(y, w.ln2, eps), C.PathW(*[None] * 8, *unpack_mlp(w.wm)))

    for i in range(33):
        if i in (0, 30, 32):
            X, ref = fp32(i)
            real = keep[Ub:][own][tok]
            ms, err, top = {}, {}, {}
            for new in (False, True):
                f, args = fn[new]
                y, d = f(x, eng.den0, *args(i))
                y = y.cpu()[tok].float()
                err[new], top[new] = float((y - ref)[real].norm() / (ref - X)[real].norm()), float(d.cpu()[-1])
            t = {s: [] for s in (False, True)}
            for _ in range(7):
                for s in (False, True):
                    f, args = fn[s]
                    t[s].append((chain(f, args(i), 24) - chain(f, args(i), 8)) / 16)
            ms = {s: statistics.median(t[s]) for s in t}
            saved.append(ms[False] - ms[True])
            say(f"layer {i}: error of the layer's own output against FP32: two all-to-alls {err[False]:.2e}, one all-gather {err[True]:.2e}; "
                f"largest row sum {top[False]:.1e}, {top[True]:.1e}")
            if not err[True] <= 1.1 * err[False]:
                say(f"layer {i}: the new layer's error is more than 1.1 x the old one's")
            log(f"TIME layer {i}: two all-to-alls {ms[False]:.3f} ms (min {min(t[False]):.3f}), one all-gather {ms[True]:.3f} ms "
                f"(min {min(t[True]):.3f}), saved {saved[-1]:.3f}")
        f, args = fn[True]
        x = eng._throttle(f(x, eng.den0, *args(i)))[0]
    gate = torch.tensor([statistics.median(saved)])
    dist.broadcast(gate, 0)
    if float(gate) < float(a[3]):
        raise SystemExit(f"STOP: a layer saves {float(gate):.3f} ms, below {a[3]}")

    # ---- 2. whole calls
    new_g, geom, new_w = eng.gen_split_g, eng.split_geom, eng.split_w

    def run(c, new, reps):
        if new:
            eng.gen_split_g, eng.split_geom, eng.split_w = new_g, geom, new_w
        else:
            kv, _, _ = eng.und_kv[c[0]]
            _, cd, sd, _ = eng.gen_geom[c[0]]
            eng.gen_split_g = lambda x, den, cs, ss, k, v, md, qm, *w: old_g(x, den, cs, ss, k, v, md, *w)
            eng.split_geom, eng.split_w = {c[0]: (cd, sd, None, kv, eng.gen_geom[c[0]][3])}, old_w
        ts = []
        for _ in range(reps):
            dist.all_reduce(torch.zeros(1))
            t = time.perf_counter()
            h = gen(*c)
            eng.pred.cpu()
            ts.append(1e3 * (time.perf_counter() - t))
        return h.cpu(), ts

    for i, c in enumerate(calls):
        c = (c[0], c[1], None, None, *c[4:])
        ts, out = {True: [], False: []}, {}
        run(c, False, 1), run(c, True, 1)
        for _ in range(4):
            for s in (True, False):
                out[s], t = run(c, s, 4)
                ts[s] += t
        sums = [None] * world
        dist.all_gather_object(sums, hashlib.sha256(out[True].view(torch.int16).numpy().tobytes()).hexdigest())
        same = len(set(sums)) == 1
        limit, E.DEN_LIMIT = E.DEN_LIMIT, 0.0
        r, _ = run(c, True, 1)
        E.DEN_LIMIT, least, E.GEN_SAMPLED_MIN = limit, E.GEN_SAMPLED_MIN, 1 << 30
        x, _ = run(c, True, 1)
        E.GEN_SAMPLED_MIN = least
        rerun = torch.equal(r, x)
        if not (same and rerun):
            failed.append(f"call {i}: ranks identical {same}, forced rerun == exact {rerun}")
        rel = lambda p, q: float((p.float() - q.float()).norm() / q.float().norm())  # noqa: E731
        log(f"CALL {i}: one all-gather {statistics.median(ts[True]):.1f} ms (min {min(ts[True]):.1f}), two all-to-alls "
            f"{statistics.median(ts[False]):.1f} ms (min {min(ts[False]):.1f}); distance from the exact kernel's call {rel(out[True], x):.2e}, "
            f"{rel(out[False], x):.2e}; ranks identical {same}; forced rerun == exact {rerun}; "
            f"all {[[round(t) for t in ts[s]] for s in (True, False)]}")
    say("largest row sum", f"{eng.den_seen:.2e}")
    if failed:
        raise SystemExit(f"FAILED: {failed}")
    say("OK")


if __name__ == "__main__":
    from ..neuron.launch import spawn

    argv = sys.argv[1:]
    sys.exit(spawn(_main, [0, 1, 2, 3], int(argv[2]), [argv[0], argv[1], argv[3], argv[4] if len(argv) > 4 else "0.3"]))
