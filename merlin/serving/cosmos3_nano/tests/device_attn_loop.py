"""On the device (TP=4): attention kernels of the token-split calls on real inputs: error against FP32, then ms per launch rested and in
long back-to-back loops, where the chip's power limiter acts. Not a pytest file.

    python -m merlin.serving.cosmos3_nano.tests.device_attn_loop INPUTS.pt PORT module[,module...]

INPUTS.pt: q [N, nq hd] (raw), kT, v, keep, cos, sin, qn and the FP32 output ref of one layer. The first module is the baseline.
"""

import sys
import time


def _main(rank, world, a):
    import importlib

    import nki
    import torch
    import torch.distributed as dist
    from libtorch_neuronx_lite.compile.native_backend import register
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from ..neuron import engine as E

    torch.set_grad_enabled(False)
    dev, names, d = torch.device("neuron:0"), a[1].split(","), torch.load(a[0])
    say = lambda *x: print(*x, flush=True) if rank == 0 else None  # noqa: E731
    n = d["q"].shape[0] // world
    own = slice(rank * n, (rank + 1) * n)
    turn = lambda t: t[own].t().contiguous().to(dev)  # noqa: E731
    mask = lambda m: torch.where(m, 0.0, -1.0e30).to(torch.float32)[:, None].to(dev)  # noqa: E731
    args = (turn(d["q"]), d["kT"].to(dev), d["v"].to(dev), mask(d["keep"]), mask(torch.ones(n, dtype=torch.bool)), turn(d["cos"]),
            turn(d["sin"]), d["qn"].to(dev))
    ref, fns = d["ref"][own], {}
    for m in names:
        k = wrap_nki(nki.jit(importlib.import_module("..neuron." + m, __package__).gen_attn))[2]
        fns[m] = torch.compile(lambda *t, k=k: k(*t), backend=register(), fullgraph=True, dynamic=False)
        t = time.time()
        o, den = (y.cpu().float() for y in fns[m](*args))
        o = o if tuple(o.shape) == tuple(ref.shape) else o.t()
        err = [None] * world
        dist.all_gather_object(err, float((o - ref).norm() / ref.norm()))
        say(f"{m}: ready in {time.time() - t:.0f} s, error against FP32 by rank {[f'{e:.3e}' for e in err]}, largest row sum {float(den.max()):.2e}")
        if not max(err) < 2e-2:
            raise RuntimeError(f"{m}: error {err}")

    def loop(f, launches):
        pend, st = [], []
        for _ in range(launches):
            pend.append(f(*args)[0])
            if len(pend) > E.LAG:
                E.wait(pend.pop(0))
                st.append(time.perf_counter())
        for t in pend:
            E.wait(t)
        return st

    rate = lambda st: 1e3 * (st[-1] - st[0]) / (len(st) - 1)  # noqa: E731
    for m in names * 2:
        time.sleep(4)
        dist.all_reduce(torch.zeros(1))
        st = loop(fns[m], 1400)
        every = [None] * world
        dist.all_gather_object(every, (rate(st[:30]), rate([t for t in st if t - st[0] > 3])))
        rested, settled = ([e[i] for e in every] for i in (0, 1))
        say(f"LOOP {m}: ms per launch, mean of ranks: rested {sum(rested) / world:.3f}, sustained {sum(settled) / world:.3f} "
            f"({min(settled):.3f} to {max(settled):.3f}), loop {st[-1] - st[0]:.1f} s")


if __name__ == "__main__":
    from ..neuron.launch import spawn

    v = sys.argv[1:]
    sys.exit(spawn(_main, [0, 1, 2, 3], int(v[1]), [v[0], v[2]]))
