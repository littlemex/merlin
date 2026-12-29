"""On the device (TP=4), real 93-frame calls: token-split layers at the lengths of ``engine.split_lengths`` against the same layers
at the padded lengths (a quarter of the gen bucket, the whole prompt bucket). Not a pytest file.

    COSMOS3_GEN_ATTN_NKI=1 COSMOS3_GEN_AR_BF16=1 python -m merlin.serving.cosmos3_nano.tests.device_gen_lengths MODEL CALLS.pt FP32.pt PORT [EVAL_DIR]

1. Every call of CALLS.pt (bench/capture.py's format) through the model: error of its output against FP32.pt.
2. Layers 0, 30, 32 of the first call: time, and error against FP32 of every 64th token.
3. Whole-call times in turns, whether every rank holds the same bits, and the forced rerun with the exact kernel."""

import hashlib
import statistics
import sys
import time


def _main(rank, world, a):
    import torch
    import torch.distributed as dist

    from ..model import core as C
    from ..neuron import engine as E
    from ..neuron.driver import DeviceBackbone, Driver, follow
    from ..neuron.mlp_nki import unpack_mlp

    if a[3]:
        sys.path.insert(0, a[3])
        import locfree

        locfree.apply()
    t0 = time.time()
    say = lambda *x: print(f"[{time.time() - t0:5.0f}s r{rank}]", *x, flush=True)  # noqa: E731
    log = say if rank == 0 else (lambda *x: None)
    rel = lambda p, q: float((p.float() - q.float()).norm() / q.float().norm())  # noqa: E731
    NEW, OLD = "real", "padded"
    lengths = {NEW: E.split_lengths, OLD: lambda N, U, tp: (E.bucket(N, E.GEN_BUCKETS, E.GEN_ALIGN, E.GEN_MAX) // tp, E.bucket(U, E.UND_BUCKETS))}
    eng = E.TPEngine(a[0], rank, world, log=log)
    hd, eps, dev = eng.cfg.head_dim, eng.cfg.rms_norm_eps, eng.dev
    assert eng.split_w
    calls, tables, geom, gen = [], {}, {NEW: {}, OLD: {}}, eng.gen

    def call(c, s):
        """gen of the call c in layout s, with the tables of its handle built for s."""
        E.split_lengths = lengths[s]
        if c[2] is not None:
            tables[c[0]] = c[2:4]
        if c[0] in geom[s]:
            eng.split_geom[c[0]] = geom[s][c[0]]
            return gen(c[0], c[1], None, None, *c[4:])
        h = gen(c[0], c[1], *tables[c[0]], *c[4:])
        geom[s][c[0]] = eng.split_geom[c[0]]
        return h

    def traced(*c):  # the model runs every call twice: first at the real lengths
        calls.append(c)
        return call(c, OLD if len(calls) % 2 == 0 else NEW)

    eng.gen = traced
    if rank == 0:
        from ..model.reference import Cosmos3Omni
        from ..model.weights import Source, load_heads

        drv = Driver(eng, world)
        try:
            m = Cosmos3Omni(eng.cfg, load_heads(Source(a[0]), eng.cfg, with_lm_head=False), DeviceBackbone(drv), cache_und=True)
            for i, ((kw, _), gold) in enumerate(zip(torch.load(a[1], weights_only=False)["calls"], torch.load(a[2], weights_only=False))):
                out = {}
                for s in (NEW, OLD):
                    y = m(**kw)
                    y = y[0][0] if isinstance(y, tuple) else y.sample[0]
                    out[s] = y.reshape(gold.shape).clone()
                say(f"FP32 call {i}: error at the real lengths {rel(out[NEW], gold):.5f}, at the padded lengths {rel(out[OLD], gold):.5f}, "
                    f"distance {rel(out[NEW], out[OLD]):.2e}")
        finally:
            drv.stop()
    else:
        follow(eng)
    calls, failed = calls[::2], []
    if eng.reruns:
        failed.append("a real call was computed again")

    # ---- one layer
    c = calls[0]
    N, ch = c[1].shape[0], c[1].shape[1] - 1
    _, U, _ = eng.und_kv[c[0]]
    _, cd, sd, _ = eng.gen_geom[c[0]]
    cos, sin = cd.cpu().float()[:N], sd.cpu().float()[:N]
    rows = torch.cat([c[1][:, :ch], torch.ones(N, 1, dtype=E.BF16), c[1][:, ch:]], 1)
    n = {s: lengths[s](N, U, world)[0] for s in lengths}
    own = lambda t, s: eng._pad(t, n[s] * world)[rank * n[s]:(rank + 1) * n[s]].contiguous().to(dev)  # noqa: E731
    x = eng.in_g(own(rows, NEW), c[4].to(dev), *eng.in_dev)
    tok = torch.arange(rank, N, 64)

    def args(i, s):
        rope, own_rows, kv, ms = geom[s][c[0]]
        return (*rope, *kv[i], ms, *own_rows, *eng.split_w[i])

    def fp32(X, i):
        w = E.SplitW(*[t.cpu().float() for t in eng.split_w[i]])
        uk, uv = (t.cpu().float()[:U].reshape(U, -1, hd) for t in geom[NEW][c[0]][2][i])
        kw = uk.shape[1] * hd
        h = C.rmsnorm(X, torch.ones(X.shape[1]), eps)  # ln1 is inside wqkv
        k = C.apply_rope(C.rmsnorm((h @ w.wqkv[:, -2 * kw:-kw]).reshape(N, -1, hd), w.kn, eps), cos, sin)
        v = (h @ w.wqkv[:, -kw:]).reshape(N, -1, hd)
        q = C.apply_rope(C.rmsnorm((h[tok] @ w.wqkv[:, :-2 * kw]).reshape(len(tok), -1, hd), w.qn, eps), cos[tok], sin[tok])
        y = X[tok] + C.attend(q, torch.cat([uk, k]), torch.cat([uv, v]), torch.ones(1, U + N, dtype=torch.bool)).reshape(len(tok), -1) @ w.wo
        return y + C.mlp(C.rmsnorm(y, w.ln2, eps), C.PathW(*[None] * 8, *unpack_mlp(w.wm)))

    def chain(x, ar, m):
        dist.all_reduce(torch.zeros(1))
        pend, t = [], time.perf_counter()
        for _ in range(m):
            pend.append(eng.gen_split_g(x, eng.den0, *ar)[0])
            if len(pend) > E.LAG:
                E.wait(pend.pop(0))
        E.wait(pend[-1])
        return 1e3 * (time.perf_counter() - t)

    for i in range(33):
        if i in (0, 30, 32):
            X = eng.gather_g(x).cpu()[:N]
            xs, ref = {s: own(X, s) for s in lengths}, fp32(X.float(), i)
            err, t = {}, {s: [] for s in lengths}
            for s in lengths:
                y = eng.gather_g(eng.gen_split_g(xs[s], eng.den0, *args(i, s))[0]).cpu()[tok].float()
                err[s] = float((y - ref).norm() / (ref - X[tok].float()).norm())
            for _ in range(9):
                for s in lengths:
                    t[s].append((chain(xs[s], args(i, s), 24) - chain(xs[s], args(i, s), 8)) / 16)
            say(f"layer {i}: error of the layer's own output against FP32: real lengths {err[NEW]:.3e}, padded {err[OLD]:.3e}")
            log(f"TIME layer {i}: real lengths {n[NEW]}: {statistics.median(t[NEW]):.3f} ms (min {min(t[NEW]):.3f}), padded {n[OLD]}: "
                f"{statistics.median(t[OLD]):.3f} ms (min {min(t[OLD]):.3f})")
        x = eng._throttle(eng.gen_split_g(x, eng.den0, *args(i, NEW)))[0]

    # ---- whole calls
    def run(c, s, reps):
        ts = []
        for _ in range(reps):
            dist.all_reduce(torch.zeros(1))
            t = time.perf_counter()
            h = call(c, s)
            eng.pred.cpu()
            ts.append(1e3 * (time.perf_counter() - t))
        return h.cpu(), ts

    for i, c in enumerate(calls):
        c = (c[0], c[1], None, None, *c[4:])
        ts, out = {s: [] for s in lengths}, {}
        for s in lengths:
            run(c, s, 1)
        for _ in range(5):
            for s in lengths:
                out[s], t = run(c, s, 4)
                ts[s] += t
        sums = [None] * world
        dist.all_gather_object(sums, hashlib.sha256(out[NEW].view(torch.int16).numpy().tobytes()).hexdigest())
        same = len(set(sums)) == 1
        limit, E.DEN_LIMIT = E.DEN_LIMIT, 0.0
        r, _ = run(c, NEW, 1)
        E.DEN_LIMIT, least, E.GEN_SAMPLED_MIN = limit, E.GEN_SAMPLED_MIN, 1 << 30
        x, _ = run(c, NEW, 1)
        E.GEN_SAMPLED_MIN = least
        rerun = torch.equal(r, x)
        if not (same and rerun):
            failed.append(f"call {i}: ranks identical {same}, forced rerun == exact {rerun}")
        log(f"CALL {i}: real lengths {statistics.median(ts[NEW]):.1f} ms (min {min(ts[NEW]):.1f}), padded {statistics.median(ts[OLD]):.1f} ms "
            f"(min {min(ts[OLD]):.1f}); distance from the exact kernel's call {rel(out[NEW], x):.2e}, {rel(out[OLD], x):.2e}; ranks identical "
            f"{same}; forced rerun == exact {rerun}; all {[[round(t) for t in ts[s]] for s in lengths]}")
    say("largest row sum", f"{eng.den_seen:.2e}")
    if failed:
        raise SystemExit(f"FAILED: {failed}")
    say("OK")


if __name__ == "__main__":
    from ..neuron.launch import spawn

    argv = sys.argv[1:]
    sys.exit(spawn(_main, [0, 1, 2, 3], int(argv[3]), [*argv[:3], argv[4] if len(argv) > 4 else ""]))
