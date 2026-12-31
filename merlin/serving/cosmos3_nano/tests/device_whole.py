"""On the device (TP=4): whole video calls: error against FP32 and ms per call, rested and back to back. Not a pytest file.

    python -m merlin.serving.cosmos3_nano.tests.device_whole MODEL CALLS.pt[,CALLS.pt ...] FP32.pt[,FP32.pt ...] EVAL_DIR PORT
"""

import statistics as st
import sys
import time


def _main(rank, world, a):
    import torch

    sys.path.insert(0, a[3])
    import locfree

    locfree.apply()
    from ..model.reference import Cosmos3Omni
    from ..model.weights import Source, load_heads
    from ..neuron.driver import DeviceBackbone, Driver, follow
    from ..neuron.engine import TPEngine

    t0 = time.time()
    say = lambda *x: print(f"[{time.time() - t0:4.0f}s]", *x, flush=True) if rank == 0 else None  # noqa: E731
    eng = TPEngine(a[0], rank, world, log=say)
    if rank:
        return follow(eng)
    drv = Driver(eng, world)
    try:
        m = Cosmos3Omni(eng.cfg, load_heads(Source(a[0]), eng.cfg, with_lm_head=False), DeviceBackbone(drv), cache_und=True)
        for calls, ref in zip(a[1].split(","), a[2].split(",")):
            say(calls)
            calls, ref = [kw for kw, _ in torch.load(calls, weights_only=False)["calls"]], torch.load(ref, weights_only=False)
            for kw, r in zip(calls, ref):
                o = m(**kw)[0][0].float()
                say(f"error against FP32 {float((o - r).norm() / r.norm()):.5f}")

            def run(gap, n):
                ms = []
                for i in range(n):
                    time.sleep(gap)
                    t = time.perf_counter()
                    m(**calls[i % len(calls)])
                    ms.append(1e3 * (time.perf_counter() - t))
                return ms

            run(0, 4)
            say(f"RESTED (1 s before each call) median {st.median(run(1, 8)):.1f} ms")
            time.sleep(5)
            ms = run(0, 40)
            say(f"SUSTAINED (last 20 of 40 back to back) median {st.median(ms[-20:]):.1f} ms, first 5 {st.median(ms[:5]):.1f}")
            say(f"calls computed again {eng.reruns}, largest row sum on rank 0 {eng.den_seen:.2e}")
    finally:
        drv.stop()


if __name__ == "__main__":
    from ..neuron.launch import spawn

    v = sys.argv[1:]
    sys.exit(spawn(_main, [0, 1, 2, 3], int(v[4]), v[:4]))
