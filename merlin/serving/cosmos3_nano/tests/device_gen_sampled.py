"""On the device (TP=4), real 93-frame calls: the sampled gen attention kernel against the exact one. Not a pytest file.

    COSMOS3_GEN_ATTN_NKI=1 COSMOS3_GEN_AR_BF16=1 python -m merlin.serving.cosmos3_nano.tests.device_gen_sampled MODEL CALLS.pt PORT

Per call of CALLS.pt (bench/capture.py's format): whole-call times of both kernels, the largest softmax row sum per layer, reruns,
and the forced fallback, which must be bit-identical to the exact path. Then, for the q / k / v of the layers with the
largest gaps, one kernel launch of each kind: error against FP32 and time."""

import statistics
import sys
import time


def _main(rank, world, a):
    import torch
    import torch.distributed as dist

    from ..model import core as C
    from ..neuron import engine as E
    from ..neuron.driver import DeviceBackbone, Driver, follow
    from ..neuron.engine import TPEngine

    if a[3]:  # the benchmark's graph lookup, so that graphs compiled ahead are found
        sys.path.insert(0, a[3])
        import locfree

        locfree.apply()
    say = lambda *x: print(f"[r{rank}]", *x, flush=True)  # noqa: E731
    eng = TPEngine(a[0], rank, world, log=say if rank == 0 else (lambda *x: None))
    sync = lambda: dist.all_reduce(torch.zeros(1))  # noqa: E731  (dist.barrier asks for an accelerator)
    calls, gen = [], eng.gen
    eng.gen = lambda *x: (calls.append(x), gen(*x))[1]
    if rank == 0:
        from ..model.reference import Cosmos3Omni
        from ..model.weights import Source, load_heads

        drv = Driver(eng, world)
        try:
            m = Cosmos3Omni(eng.cfg, load_heads(Source(a[0]), eng.cfg, with_lm_head=False), DeviceBackbone(drv), cache_und=True)
            for kw, _ in torch.load(a[1], weights_only=False)["calls"]:
                m(**kw)
        finally:
            drv.stop()
    else:
        follow(eng)
    say("reruns after the real calls:", eng.reruns, f"largest row sum {eng.den_seen:.3e}")
    failed, dens = eng.reruns > 0, []
    real_check = eng._sampled_failed

    def timed(args, reps=5):
        ts = []
        for _ in range(reps):
            sync()
            t = time.perf_counter()
            gen(*args)
            eng.pred.cpu()
            ts.append(1e3 * (time.perf_counter() - t))
        return eng.pred.cpu(), statistics.median(ts)

    for i, c in enumerate(calls):
        c = (c[0], c[1], None, None, *c[4:])
        eng._sampled_failed = lambda d: (dens.append(d.cpu()), real_check(d))[1]
        _, t_s = timed(c)
        eng._sampled_failed = lambda d: False
        s, t_nocheck = timed(c)
        limit, E.DEN_LIMIT = E.DEN_LIMIT, 0.0
        eng._sampled_failed = real_check
        n = eng.reruns
        r, _ = timed(c, 1)
        assert eng.reruns == n + 1
        E.DEN_LIMIT, least, E.GEN_SAMPLED_MIN = limit, E.GEN_SAMPLED_MIN, 1 << 30
        x, t_x = timed(c)
        E.GEN_SAMPLED_MIN = least
        same = torch.equal(r, x)
        failed |= not same
        d = dens[-1].log() + 65  # about the largest gap + log of the number of keys that share it
        say(f"call {i}: sampled {t_s:.1f} ms, without the check {t_nocheck:.1f}, exact {t_x:.1f}; forced fallback == exact: {same}; "
            f"sampled vs exact rel {float((s.float() - x.float()).norm() / x.float().norm()):.2e}; "
            f"log(row sum) + 65 per layer {[round(float(y), 1) for y in d]}")
    # one layer
    c = calls[0]
    kv, U, Ub = eng.und_kv[c[0]]
    N = c[1].shape[0]
    Nb = E.bucket(N, E.GEN_BUCKETS, E.GEN_ALIGN, E.GEN_MAX)
    _, cd, sd, md = eng.gen_geom[c[0]]
    ch = c[1].shape[1] - 1
    x = eng.in_g(eng._pad(torch.cat([c[1][:, :ch], torch.ones(N, 1, dtype=E.BF16), c[1][:, ch:]], 1), Nb).to(eng.dev),
                 c[4].to(eng.dev), *eng.in_dev)
    fns = {"exact": eng._comp(lambda *y: E._GEN_ATTN(*y)), "sampled": eng._comp(lambda *y: E._GEN_ATTN_SAMPLED(*y))}
    keep = (md.cpu()[:, 0] == 0)[None]
    for layer in range(33):
        k, v = kv[layer]
        if layer in (0, 30, 32):
            q, kg, vg = C.project_qkv(x.cpu(), C.PathW(*[t.cpu() for t in eng.gen_w[layer]]), cd.cpu(), sd.cpu(),
                                      eng.cfg.head_dim, eng.cfg.rms_norm_eps)
            kk, vv = torch.cat([k.cpu(), kg]), torch.cat([v.cpu(), vg])
            args = [t.contiguous().to(eng.dev) for t in (q.reshape(Nb, -1).t(), kk.reshape(Ub + Nb, -1).t(),
                                                        vv.reshape(Ub + Nb, -1))] + [md]
            ref = C.attend(q.float(), kk.float(), vv.float(), keep, 1024)[:N]
            for name, f in fns.items():
                out = f(*args)
                o = (out if name == "exact" else out[0]).cpu().t().float()[:N]
                sync()
                t = time.perf_counter()
                for _ in range(20):
                    out = f(*args)
                    E.wait(out)
                ms = 1e3 * (time.perf_counter() - t) / 20
                say(f"layer {layer} {name}: rel vs FP32 {float((o - ref).norm() / ref.norm()):.3e}, {ms:.2f} ms per launch",
                    "" if name == "exact" else f"largest row sum {float(out[1].cpu().max()):.2e}")
        x = eng._throttle(eng.gen_gs[True](x, cd, sd, k, v, md, *eng.gen_w[layer]))
    if failed:
        raise SystemExit("FAILED: a rerun on a real call, or the fallback differs from the exact path")
    say("OK")


if __name__ == "__main__":
    from ..neuron.launch import spawn

    argv = sys.argv[1:]
    sys.exit(spawn(_main, [0, 1, 2, 3], int(argv[2]), [argv[0], argv[1], None, argv[3] if len(argv) > 3 else ""]))
