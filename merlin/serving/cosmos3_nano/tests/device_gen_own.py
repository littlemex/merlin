"""On the device (TP=4), real 93-frame calls: variants of the token-split gen layer. Not a pytest file.

    COSMOS3_GEN_ATTN_NKI=1 COSMOS3_GEN_AR_BF16=1 python -m merlin.serving.cosmos3_nano.tests.device_gen_own MODEL CALLS.pt PORT EVAL_DIR

- a2a: q / k / v and o exchanged around the head-split kernel with two all-to-alls, the input norm computed (plan 3)
- own: the engine's (one all-gather of K and V, own queries, input norm inside the weights)
- ownqk: own, with the QK norm and RoPE of q inside the kernel (gen_attn_ownqk_nki.py)

Per call of CALLS.pt (bench/capture.py's format; CALLS_fp32.pt holds the FP32 outputs) and variant: error against FP32 through the
driver; whole-call times in turns, back to back and after a pause (the device slows down under steady load); whether every rank holds
the same bits; the forced rerun with the exact kernel. Then layers 0 and 30 alone, each timing after a pause."""

import hashlib
import statistics
import sys
import time


def _main(rank, world, a):
    import nki
    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from ..model import core as C
    from ..model.weights import GEN, Source, load_heads, load_path
    from ..neuron import engine as E
    from ..neuron import gen_attn_ownqk_nki
    from ..neuron.driver import DeviceBackbone, Driver, follow

    sys.path.insert(0, a[2])
    import locfree

    locfree.apply()
    # every variant at the padded lengths; device_gen_lengths.py measures the real ones
    E.split_lengths = lambda N, U, tp: (E.bucket(N, E.GEN_BUCKETS, E.GEN_ALIGN, E.GEN_MAX) // tp, E.bucket(U, E.UND_BUCKETS))
    t0 = time.time()
    say = lambda *x: print(f"[{time.time() - t0:5.0f}s r{rank}]", *x, flush=True)  # noqa: E731
    log = say if rank == 0 else (lambda *x: None)
    qk_kernel = wrap_nki(nki.jit(gen_attn_ownqk_nki.gen_attn))[2]
    eng = E.TPEngine(a[0], rank, world, log=log)
    cfg = eng.cfg
    hd, eps, kv1 = cfg.head_dim, cfg.rms_norm_eps, cfg.num_key_value_heads // world * cfg.head_dim
    q1 = cfg.num_attention_heads // world * hd
    a2a = lambda t: fc.all_to_all_single(t.contiguous(), None, None, dist.group.WORLD)  # noqa: E731

    def a2a_body(x, den, cos, sin, und_k, und_v, kmask, ln1, *w):  # wqkv: the columns of rank 0's heads (q, k, v), then rank 1's, ...
        w = E.SplitW(*w)
        n, N = x.shape[0], cos.shape[0]
        y = a2a((C.rmsnorm(x, ln1, eps) @ w.wqkv).reshape(n, world, -1).permute(1, 0, 2)).reshape(N, -1)
        q, k, v = (t.reshape(N, -1, hd) for t in (y[:, :q1], y[:, q1:q1 + kv1], y[:, q1 + kv1:]))
        q, k = C.apply_rope(C.rmsnorm(q, w.qn, eps), cos, sin), C.apply_rope(C.rmsnorm(k, w.kn, eps), cos, sin)
        oT, d = E.attn_nki(q, k, v, und_k, und_v, kmask, E._GEN_ATTN_SAMPLED)
        o = a2a(oT.t().reshape(world, n, -1))
        return E.split_finish(x, o.permute(1, 0, 2).reshape(n, -1), w), torch.cat([den[1:], d.amax().reshape(1)])

    def ownqk_body(x, den, cos, sin, und_k, und_v, kmask, qmask, cosT, sinT, *w):
        w = E.SplitW(*w)
        kvw = und_k.shape[1]
        q, k, v = E.split_project(x, w, kvw, eps)
        kv = E._gather(torch.cat([E.norm_rope(k, w.kn, cos, sin, eps), v], 1))
        oT, d = qk_kernel(q.t().contiguous(), torch.cat([und_k, kv[:, :kvw]], 0).t().contiguous(),
                          torch.cat([und_v, kv[:, kvw:]], 0).contiguous(), kmask, qmask, cosT, sinT, w.qn)
        return E.split_finish(x, oT.t(), w), torch.cat([den[1:], d.amax().reshape(1)])

    a2a_g, qk_g, own_g = eng._comp(a2a_body), eng._comp(ownqk_body), eng.gen_split_g
    a2a_w, src = [], Source(a[0])
    for i, w in enumerate(eng.split_w):
        ws = [load_path(src, cfg, i, GEN, E.BF16, world, r) for r in range(world)]
        a2a_w.append((eng.gen_w[i].ln1, *w._replace(wqkv=torch.cat([t for s in ws for t in (s.wq, s.wk, s.wv)], 1).to(eng.dev))))
    now, ropeT = {"handle": None, "layer": 0}, {}

    def as_a2a(x, den, cs, ss, k, v, md, qm, *w):  # called as the engine calls its own graph, layer after layer
        i, h = now["layer"], now["handle"]
        now["layer"] = (i + 1) % eng.L
        _, cd, sd, _ = eng.gen_geom[h]
        return a2a_g(x, den, cd, sd, *eng.und_kv[h][0][i], md, *a2a_w[i])

    def as_ownqk(x, den, cs, ss, k, v, md, qm, *w):
        if id(cs) not in ropeT:
            ropeT[id(cs)] = (cs, *[t.cpu().t().contiguous().to(eng.dev) for t in (cs, ss)])
        return qk_g(x, den, cs, ss, k, v, md, qm, *ropeT[id(cs)][1:], *w)

    variants = {"a2a": as_a2a, "own": own_g, "ownqk": as_ownqk}
    calls, gen = [], eng.gen

    def spy(*x):
        calls.append(x)
        now["handle"] = x[0]
        return gen(*x)

    eng.gen, failed = spy, []
    if rank == 0:
        from ..model.reference import Cosmos3Omni

        heads = load_heads(src, cfg, with_lm_head=False)
        fx = torch.load(a[1], weights_only=False)["calls"]
        gold = torch.load(a[1].replace(".pt", "_fp32.pt"), weights_only=False)
    for name, g in variants.items():
        eng.gen_split_g = g
        calls.clear()
        if rank != 0:
            follow(eng)
            continue
        drv = Driver(eng, world)
        try:
            m = Cosmos3Omni(cfg, heads, DeviceBackbone(drv), cache_und=True)
            for i, (kw, _) in enumerate(fx):
                out = m(**kw)
                out = (out[0][0] if isinstance(out, tuple) else out.sample[0]).float()
                say(f"FP32 call {i} {name}: relative error {float((out - gold[i]).norm() / gold[i].norm()):.5f}")
        finally:
            drv.stop()
    if eng.reruns:
        failed.append("a real call was computed again")

    def run(c, name, reps, pause=0.0):
        eng.gen_split_g, now["handle"], ts = variants[name], c[0], []
        for _ in range(reps):
            time.sleep(pause)
            dist.all_reduce(torch.zeros(1))
            t = time.perf_counter()
            h = gen(*c)
            eng.pred.cpu()
            ts.append(1e3 * (time.perf_counter() - t))
        return h.cpu(), ts

    med = statistics.median
    for i, c in enumerate(calls):
        c = (c[0], c[1], None, None, *c[4:])
        busy, idle, out = ({s: [] for s in variants} for _ in range(3))
        for s in variants:
            run(c, s, 1)
        for _ in range(3):
            for s in variants:
                idle[s] += run(c, s, 3, 1.0)[1]
            for s in variants:
                out[s], t = run(c, s, 4)
                busy[s] += t
        limit, E.DEN_LIMIT = E.DEN_LIMIT, 0.0
        rerun, _ = run(c, "own", 1)
        E.DEN_LIMIT, least, E.GEN_SAMPLED_MIN = limit, E.GEN_SAMPLED_MIN, 1 << 30
        exact, _ = run(c, "own", 1)
        E.GEN_SAMPLED_MIN = least
        if not torch.equal(rerun, exact):
            failed.append(f"call {i}: the forced rerun differs from the exact path")
        for s in variants:
            sums = [None] * world
            dist.all_gather_object(sums, hashlib.sha256(out[s].view(torch.int16).numpy().tobytes()).hexdigest())
            if len(set(sums)) != 1:
                failed.append(f"call {i} {s}: ranks differ")
            log(f"CALL {i} {s}: after 1 s of rest {med(idle[s]):.1f} ms (min {min(idle[s]):.1f}), back to back {med(busy[s]):.1f} ms (min "
                f"{min(busy[s]):.1f}); ranks identical {len(set(sums)) == 1}; from the exact kernel's call "
                f"{float((out[s].float() - exact.float()).norm() / exact.float().norm()):.2e}; {[round(t) for t in idle[s]]} {[round(t) for t in busy[s]]}")
        log(f"CALL {i}: forced rerun == exact {torch.equal(rerun, exact)}")

    c = calls[0]
    cs, ss, qm, kv_all, _ = eng.split_geom[c[0]]
    x = torch.randn(cs.shape[0], cfg.hidden_size, generator=torch.Generator().manual_seed(rank)).to(E.BF16).to(eng.dev)

    def chain(g, i, m):
        time.sleep(0.5)
        dist.all_reduce(torch.zeros(1))
        pend, t = [], time.perf_counter()
        for _ in range(m):
            now["layer"] = i
            pend.append(g(x, eng.den0, cs, ss, *kv_all[i], eng.gen_geom[c[0]][3], qm, *eng.split_w[i])[0])
            if len(pend) > E.LAG:
                E.wait(pend.pop(0))
        E.wait(pend[-1])
        return 1e3 * (time.perf_counter() - t)

    now["handle"] = c[0]
    for i in (0, 30):
        t = {s: [] for s in variants}
        for _ in range(7):
            for s, g in variants.items():
                t[s].append((chain(g, i, 14) - chain(g, i, 4)) / 10)
        log(f"LAYER {i}: " + ", ".join(f"{s} {med(t[s]):.3f} ms (min {min(t[s]):.3f}, max {max(t[s]):.3f})" for s in variants))
    say("largest row sum", f"{eng.den_seen:.2e}")
    if failed:
        raise SystemExit(f"FAILED: {failed}")
    say("OK")


if __name__ == "__main__":
    from ..neuron.launch import spawn

    argv = sys.argv[1:]
    sys.exit(spawn(_main, [0, 1, 2, 3], int(argv[2]), [argv[0], argv[1], argv[3]]))
