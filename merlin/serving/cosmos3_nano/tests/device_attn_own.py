"""On the device (TP=4), 93-frame shapes: what a layer pays around the attention kernel when queries stay on their token's
rank (one K/V all-gather), against the two all-to-alls of the head-split kernel; then one launch of the kernel. Not a pytest file.

    python -m merlin.serving.cosmos3_nano.tests.device_attn_own PORT EVAL_DIR SPAN_INCREASE_MS [LIMIT_MS]

The kernel runs only if the best exchange + SPAN_INCREASE_MS is within LIMIT_MS (0.83) on rank 0.
"""

import statistics
import sys
import time
from collections import deque

N, UB = 9472, 128


def _main(rank, world, a):
    import nki
    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc
    from libtorch_neuronx_lite.compile.native_backend import register
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from ..model import core as C
    from ..neuron import engine as E
    from ..neuron import gen_attn_own_nki, gen_attn_sampled_nki

    if a[0]:
        sys.path.insert(0, a[0])
        import locfree

        locfree.apply()
    t00 = time.time()
    say = lambda *x: print(f"[{time.time() - t00:5.0f}s r{rank}]", *x, flush=True)  # noqa: E731
    log = say if rank == 0 else (lambda *x: None)
    BF, n, M = torch.bfloat16, N // world, UB + N
    dev = torch.device("neuron:0")
    own_k, smp_k = (wrap_nki(nki.jit(m.gen_attn))[2] for m in (gen_attn_own_nki, gen_attn_sampled_nki))
    comp = lambda f: torch.compile(f, backend=register(), fullgraph=True, dynamic=False)  # noqa: E731
    group = dist.group.WORLD
    a2a = lambda t: fc.all_to_all_single(t.contiguous(), None, None, group)  # noqa: E731
    gather = lambda t: fc.all_gather_tensor(t.contiguous(), 0, group)  # noqa: E731
    T = lambda t: t.t().contiguous()  # noqa: E731

    # today's branch: head-split kernel
    def a2a_qkv(q, k, v, uk, uv):  # own tokens, all heads -> this rank's heads, all tokens, kernel layouts
        y = a2a(torch.stack([torch.cat(p, 1) for p in zip(q.split(1024, 1), k.split(256, 1), v.split(256, 1))])).reshape(N, -1)
        return T(y[:, :1024]), T(torch.cat([uk, y[:, 1024:1280]], 0)), torch.cat([uv, y[:, 1280:]], 0)

    def a2a_o(oT):
        return a2a(oT.t().reshape(world, n, 1024)).permute(1, 0, 2).reshape(n, -1).contiguous()

    # own-token queries: every variant returns the kernel's inputs qT, kT, v
    def rows(q, k, v, uk, uv):  # gather [k | v] by rows, transpose after
        y = gather(torch.cat([k, v], 1))
        return T(q), T(torch.cat([uk, y[:, :1024]], 0)), torch.cat([uv, y[:, 1024:]], 0)

    def cols(q, k, v, uk, uv):  # transpose the own k first; the blocks of k^T are joined by a copy
        y = gather(torch.cat([T(k).reshape(1, -1), v.reshape(1, -1)], 1))
        kT = y[:, :1024 * n].reshape(world, 1024, n).permute(1, 0, 2).reshape(1024, N)
        return T(q), torch.cat([T(uk), kT], 1), torch.cat([uv, y[:, 1024 * n:].reshape(N, 1024)], 0)

    def rows_local(q, k, v, uk, uv):  # all but the collective
        return T(q), T(torch.cat([uk, k], 0)), torch.cat([uv, v], 0)

    g = torch.Generator().manual_seed(0)  # the same on every rank, so each knows what the others send
    rnd = lambda *s: torch.randn(*s, generator=g).to(BF)  # noqa: E731
    Q, K, V, uk, uv, OT = rnd(N, 4096), rnd(N, 1024), rnd(N, 1024), rnd(UB, 1024), rnd(UB, 1024), rnd(N, 4096)
    own, d = slice(rank * n, (rank + 1) * n), lambda t: t.contiguous().to(dev)
    h = lambda t, w: t[:, w * rank:w * (rank + 1)]  # noqa: E731
    mine = [d(Q[own]), d(K[own]), d(V[own])]
    want = (T(Q[own]), T(torch.cat([uk, K], 0)), torch.cat([uv, V], 0))
    want_h = (T(h(Q, 1024)), T(torch.cat([h(uk, 256), h(K, 256)], 0)), torch.cat([h(uv, 256), h(V, 256)], 0))
    U, UH = [d(uk), d(uv)], [d(h(uk, 256)), d(h(uv, 256))]
    cases = {
        "a2a_qkv": (a2a_qkv, [*mine, *UH], want_h),
        "a2a_o": (a2a_o, [d(T(h(OT, 1024)))], (OT[own],)),
        "gather_alone": (lambda y: gather(y), [d(torch.cat([K[own], V[own]], 1))], (torch.cat([K, V], 1),)),
        "own_rows": (rows, [*mine, *U], want),
        "own_cols": (cols, [*mine, *U], want),
        "own_no_gather": (rows_local, [mine[0], d(K), d(V), *U], want),
        "own_q_only": (lambda q: T(q), [mine[0]], want[:1]),
    }

    def chain(f, args, m):
        dist.all_reduce(torch.zeros(1))
        pend, t = deque(), time.perf_counter()
        for _ in range(m):
            pend.append(f(*args))
            if len(pend) > E.LAG:
                E.wait(pend.popleft())
        E.wait(pend[-1])
        return 1e3 * (time.perf_counter() - t)

    def timed(name, f, args):
        t = time.time()
        fn = comp(f)
        out = fn(*args)
        E.wait(out)
        warm = time.time() - t
        ms = [(chain(fn, args, 24) - chain(fn, args, 8)) / 16 for _ in range(7)]
        log(f"TIME {name}: median {statistics.median(ms):.3f} ms per launch, min {min(ms):.3f}, max {max(ms):.3f} (warm {warm:.0f}s)")
        return statistics.median(ms), [t.cpu() for t in (out if isinstance(out, (tuple, list)) else (out,))]

    fail, med = [], {}
    for name, (f, args, ref) in cases.items():
        try:
            med[name], out = timed(name, f, args)
        except Exception as e:  # every rank fails the same way in the compiler
            say(f"{name}: FAILED {type(e).__name__} {str(e)[:600]}")
            fail.append(name)
            continue
        ok = len(out) == len(ref) and all(torch.equal(p, q) for p, q in zip(out, ref))
        say(f"{name}: values {'exact' if ok else 'WRONG'}")
        if not ok:
            fail.append(name)
    good = [med[k] for k in ("own_rows", "own_cols") if k in med and k not in fail]
    total = torch.tensor([min(good, default=1e9) + float(a[1])])
    dist.broadcast(total, 0)
    go = float(total) <= float(a[2])
    log(f"exchange + span increase {float(total):.3f} ms, limit {a[2]}; all-to-alls {med.get('a2a_qkv', 0) + med.get('a2a_o', 0):.3f} ms")
    if go:
        KEEP = torch.arange(M) < M - 100
        q, k, v = Q.reshape(N, 32, 128).clone(), torch.cat([uk, K], 0), torch.cat([uv, V], 0)
        q[::2] *= 30
        k[~KEEP], v[~KEEP] = 7.0, 100.0
        bias = torch.where(KEEP, 0.0, gen_attn_own_nki.MASKED).float()[:, None]
        qo, kd, vd = q[own].reshape(n, -1), d(T(k)), d(v)
        real = KEEP[UB:][own]
        t_own, (o, den) = timed("kernel_own", lambda *y: own_k(*y), [d(T(qo)), kd, vd, d(bias), d(bias[UB:][own])])
        t_smp, (os_, den_s) = timed("kernel_sampled", lambda *y: smp_k(*y),
                                    [d(T(q[:, 8 * rank:8 * (rank + 1)].reshape(N, -1))), d(T(h(k, 256))), d(h(v, 256)), d(bias)])
        say(f"largest row sum: own {float(den.max()):.3e}, sampled {float(den_s.max()):.3e}") if rank == 0 else None

        def err(o, qq, kk, vv, keep_q):
            idx = torch.arange(rank, len(qq), 37)
            idx = torch.cat([idx, torch.arange(len(qq) - 330, len(qq))])  # the short last block of n = 2368 too
            idx = idx[keep_q[idx]]
            ref = C.attend(qq[idx].float(), kk.reshape(M, -1, 128).float(), vv.reshape(M, -1, 128).float(), KEEP[None]).reshape(len(idx), -1)
            got = o.t()[idx].float()
            return float((got - ref).norm() / ref.norm()), float(((got - ref).norm(dim=1) / ref.norm(dim=1)).max())

        eo = err(o, q[own], k, v, real)
        es = err(os_, q[:, 8 * rank:8 * (rank + 1)], h(k, 256), h(v, 256), KEEP[UB:])
        say(f"kernel_own: error against FP32 {eo[0]:.2e} (worst query {eo[1]:.2e}); kernel_sampled {es[0]:.2e} (worst {es[1]:.2e})")
        log(f"kernel_own - kernel_sampled {t_own - t_smp:+.3f} ms")
        if not (eo[0] < 5e-3 and bool((den <= E.DEN_LIMIT).all())):
            fail.append("kernel_own")
    if fail:
        raise SystemExit(f"FAILED: {fail}")
    say("OK")


if __name__ == "__main__":
    from ..neuron.launch import spawn

    argv = sys.argv[1:]
    sys.exit(spawn(_main, [0, 1, 2, 3], int(argv[0]), [argv[1], argv[2], argv[3] if len(argv) > 3 else "0.83"]))
