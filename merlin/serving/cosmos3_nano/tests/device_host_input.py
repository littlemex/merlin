"""On the device (TP=4), the real 93-frame call: host time of each step before layer 0, on every rank, for several ways to
build and copy the input rows, in turn within one process. Not a pytest file. Outputs must equal the first way's bit for bit.

    COSMOS3_GEN_ATTN_NKI=1 COSMOS3_GEN_AR_BF16=1 python -m merlin.serving.cosmos3_nano.tests.device_host_input MODEL FX_DIR PORT EVAL_DIR
"""

import os
import statistics
import sys
import time

REPS = 8


def _main(rank, world, a):
    import torch
    import torch.distributed as dist

    from ..neuron import driver as D
    from ..neuron import engine as E

    sys.path.insert(0, a[3])
    import bench
    import locfree

    locfree.apply()
    now, ev = time.perf_counter, []
    mark = lambda name: ev.append((name, now()))  # noqa: E731
    eng = E.TPEngine(a[0], rank, world, log=lambda *x: None)
    real_rows, kept = eng._rows, {}

    def old(x, Nb):
        c = x.shape[1] - 1
        t = torch.cat([x[:, :c], torch.ones(x.shape[0], 1, dtype=E.BF16), x[:, c:]], 1)
        mark("cat")
        t = eng._pad(t, Nb)
        mark("pad")
        t = t.to(eng.dev)
        mark("rows to device")
        return t

    def fill(x, Nb):
        N, c = x.shape[0], x.shape[1] - 1
        if Nb not in kept:
            h = torch.zeros(Nb, c + 2, dtype=E.BF16)
            h[:N, c] = 1
            kept[Nb] = (h, h.to(eng.dev))
        h, d = kept[Nb]
        h[:N, :c] = x[:, :c]
        h[:N, c + 1:] = x[:, c:]
        mark("fill")
        return h, d

    def host_kept(x, Nb):
        d = fill(x, Nb)[0].to(eng.dev)
        mark("rows to device")
        return d

    def both_kept(x, Nb):
        h, d = fill(x, Nb)
        d.copy_(h)
        mark("rows to device")
        return d

    def one_thread(x, Nb):
        n = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            return both_kept(x, Nb)
        finally:
            torch.set_num_threads(n)

    def engine(x, Nb):
        d = real_rows(x, Nb)
        mark("rows to device")
        return d

    ways = {"old": old, "host kept": host_kept, "both kept": both_kept, "both kept, 1 thread": one_thread, "engine": engine}
    names, state = list(ways), {"k": -1, "seen": 0, "on": False}
    recs = {n: [] for n in names}
    gen, in_g, smp = eng.gen, eng.in_g, eng.gen_smp_g

    def gen2(*x):
        if not state["on"]:
            return gen(*x)
        way = names[state["k"] % len(names)]
        state["k"] += 1
        eng._rows, state["seen"] = ways[way], 0
        mark("gen entered")
        y = gen(*x)
        recs[way].append(list(ev))
        ev.clear()
        return y

    def in2(*x):
        mark("t_emb to device")
        y = in_g(*x)
        mark("in_g launched")
        return y

    def smp2(*x):
        if state["seen"] == 0:
            mark("layer 0")
        state["seen"] += 1
        return smp(*x)

    eng.gen, eng.in_g, eng.gen_smp_g = gen2, in2, smp2
    print(f"[r{rank}] torch threads {torch.get_num_threads()}, cpus {os.cpu_count()}, load {os.getloadavg()}", flush=True)
    outs, whole = {n: [] for n in names}, {n: [] for n in names}
    total = REPS * len(names)
    if rank == 0:
        from ..model.reference import Cosmos3Omni
        from ..model.weights import Source, load_heads

        drv = D.Driver(eng, world)
        send = D._send
        m = Cosmos3Omni(eng.cfg, load_heads(Source(a[0]), eng.cfg, with_lm_head=False), D.DeviceBackbone(drv), cache_und=True)

        def before(obj, attr, label):
            f = getattr(obj, attr)
            setattr(obj, attr, lambda *x, **k: (mark(label), f(*x, **k))[1])

        def send2(*x):
            mark("send starts")
            send(*x)
            mark("sent")

        try:
            kw = torch.load(f"{a[1]}/t2v480_93.pt", weights_only=False)["calls"][0][0]
            m(**kw)
            D._send = send2
            before(m, "_und_kv", "patchified"), before(m, "time_embed", "prompt key"), before(m.backbone, "gen_patches", "time embedding")
            send("start_stamps", ())
            eng.start_stamps = lambda: state.update(on=True, k=0)
            eng.start_stamps()
            for r in range(REPS):
                s = bench._step(kw, r)
                for n in names:
                    ev.clear()
                    mark("call")
                    t = now()
                    out = m(**s)
                    whole[n].append(1e3 * (now() - t))
                    outs[n].append((out[0][0] if isinstance(out, tuple) else out.sample[0]).clone())
        finally:
            D._send = send
            drv.stop()
    else:
        recv = D._recv

        def recv2():
            y = recv()
            ev.clear()
            mark("received")
            return y

        D._recv = recv2
        eng.start_stamps = lambda: state.update(on=True, k=0)
        D.follow(eng)
    box = [None] * world
    dist.all_gather_object(box, recs)
    if rank:
        return
    med = statistics.median
    for n in names:
        print(f"WAY {n}: whole call median {med(whole[n]):.1f} ms, {[round(t, 1) for t in whole[n]]}")
        for r in range(world):
            t0 = [x[0][1] for x in box[0][n]]  # rank 0's call start; the clock is the host's
            steps = [(box[r][n][0][j][0], med(1e3 * (x[j][1] - t) for x, t in zip(box[r][n], t0))) for j in range(len(box[r][n][0]))]
            prev, row = 0.0, []
            for name, t in steps:
                row.append(f"{name} +{t - prev:.2f}")
                prev = t
            print(f"  r{r}: layer 0 at {prev:.2f} ms: " + ", ".join(row))
    same = {n: all(torch.equal(x, y) for x, y in zip(outs[n], outs["old"])) for n in names}
    print("bit-identical to the old way:", same, "calls", total, flush=True)
    if not all(same.values()):
        raise SystemExit("FAILED: outputs differ")


if __name__ == "__main__":
    from ..neuron.launch import spawn

    sys.exit(spawn(_main, [0, 1, 2, 3], int(sys.argv[3]), sys.argv[1:]))
