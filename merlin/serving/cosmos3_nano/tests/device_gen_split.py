"""On the device (TP=4), real 93-frame calls: token-split gen layers against head / feature-split ones. Not a pytest file.

    COSMOS3_GEN_ATTN_NKI=1 COSMOS3_GEN_AR_BF16=1 python -m merlin.serving.cosmos3_nano.tests.device_gen_split MODEL CALLS.pt PORT [EVAL_DIR]

Per call of CALLS.pt (bench/capture.py's format): whole-call times of both layouts in turns, their distance, whether every rank
holds the same bits, and the forced rerun with the exact kernel."""

import hashlib
import statistics
import sys
import time


def _main(rank, world, a):
    import torch
    import torch.distributed as dist

    from ..neuron import engine as E
    from ..neuron.driver import DeviceBackbone, Driver, follow

    if a[2]:
        sys.path.insert(0, a[2])
        import locfree

        locfree.apply()
    t0 = time.time()
    say = lambda *x: print(f"[{time.time() - t0:5.0f}s r{rank}]", *x, flush=True)  # noqa: E731
    eng = E.TPEngine(a[0], rank, world, log=say if rank == 0 else (lambda *x: None))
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
    split_w, failed = eng.split_w, eng.reruns > 0
    assert split_w

    def run(c, split, reps):
        eng.split_w, ts = split_w if split else [], []
        for _ in range(reps):
            dist.all_reduce(torch.zeros(1))
            t = time.perf_counter()
            h = gen(*c)
            eng.pred.cpu()
            ts.append(1e3 * (time.perf_counter() - t))
        return h.cpu(), ts

    for i, c in enumerate(calls):
        c = (c[0], c[1], None, None, *c[4:])
        run(c, False, 1)
        ts = {True: [], False: []}
        for _ in range(3):
            for s in (True, False):
                h, t = run(c, s, 4)
                ts[s] += t
                if s:
                    hs = h
        sums = [None] * world
        dist.all_gather_object(sums, hashlib.sha256(hs.view(torch.int16).numpy().tobytes()).hexdigest())
        same = len(set(sums)) == 1
        limit, E.DEN_LIMIT = E.DEN_LIMIT, 0.0
        r, _ = run(c, True, 1)
        E.DEN_LIMIT, eng.split_w, least, E.GEN_SAMPLED_MIN = limit, [], E.GEN_SAMPLED_MIN, 1 << 30
        x, _ = run(c, False, 1)
        E.GEN_SAMPLED_MIN = least
        failed |= not (same and torch.equal(r, x))
        rel = float((hs.float() - h.float()).norm() / h.float().norm())
        if rank == 0:
            say(f"CALL {i}: split {statistics.median(ts[True]):.1f} ms, unsplit {statistics.median(ts[False]):.1f} ms; split vs unsplit "
                f"rel {rel:.2e}; ranks identical {same}; forced rerun == exact {torch.equal(r, x)}; "
                f"all {[[round(t) for t in ts[s]] for s in (True, False)]}")
    say("largest row sum", f"{eng.den_seen:.2e}")
    if failed:
        raise SystemExit("FAILED")
    say("OK")


if __name__ == "__main__":
    from ..neuron.launch import spawn

    argv = sys.argv[1:]
    sys.exit(spawn(_main, [0, 1, 2, 3], int(argv[2]), [argv[0], argv[1], argv[3] if len(argv) > 3 else ""]))
