"""On the device (TP=4), one layer's input norm + q / k / v and o_proj at the token-split shapes: the compiler's BF16 graph against
``neuron/linear_fp8_nki.linear``. Not a pytest file.

    python -m merlin.serving.cosmos3_nano.tests.device_linear_fp8 MODEL [LAYER] [N]

Prints the kernel's error against its host reference and FP32, then ms per launch of alternating long loops: the first 40 launches after
a pause (rested) and the median of the last 600 (sustained)."""

import collections
import statistics
import sys
import time


def _main(rank, world, a):
    import nki
    import torch
    import torch.distributed as dist
    import libtorch_neuronx_lite  # noqa: F401
    from libtorch_neuronx_lite.compile.native_backend import register
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from ..model import fp8 as F8
    from ..model.config import Cosmos3Config
    from ..model.weights import GEN, Source, load_path
    from ..neuron import linear_fp8_nki as L

    torch.set_grad_enabled(False)
    model, layer, n = a
    B, dev, cfg, eps = torch.bfloat16, torch.device("neuron:0"), Cosmos3Config.from_json(model), 1e-6
    sh = [load_path(Source(model), cfg, layer, GEN, B, world, r) for r in range(world)]
    qkv = torch.cat([getattr(s, f) for f in ("wq", "wk", "wv") for s in sh], 1)
    wo, ln1 = torch.cat([s.wo for s in sh], 0), sh[0].ln1
    kvw = 2 * cfg.num_key_value_heads * cfg.head_dim
    g = torch.Generator().manual_seed(rank)
    x, o = ((3 * torch.randn(n, cfg.hidden_size, generator=g)).to(B) for _ in range(2))
    (wa, sa), (wb, sb) = F8.per_channel(qkv), F8.per_channel(wo)
    K = wrap_nki(nki.jit(L.linear))[2]

    def bf16(x, oT, wqkv, wo):
        r = torch.rsqrt(x.to(torch.float32).pow(2).mean(-1, keepdim=True) + eps)
        y = x @ wqkv
        c = y.shape[1] - kvw // 2
        kv = torch.cat([y[:, -kvw:-kvw // 2], (y[:, c:] * r).to(x.dtype)], 1)
        return y[:, :-kvw].t().contiguous(), kv, (x + oT.t() @ wo).t().contiguous()

    def fp8(x, oT, ln1, one, wa, sa, wb, sb):
        xT = x.t().contiguous()
        y = K(xT, ln1, wa, sa)
        return y[:-kvw] * 1.0, y[-kvw:].t().contiguous(), xT + K(oT, one, wb, sb)

    comp = lambda f: torch.compile(f, backend=register(), fullgraph=True, dynamic=False)  # noqa: E731
    put = lambda *t: [v.contiguous().to(dev) for v in t]  # noqa: E731
    u8 = lambda w: L.pack_linear(w).view(torch.uint8)  # noqa: E731
    base = put(x, o.t())
    fns = dict(bf16=(comp(bf16), base + put((qkv.float() * ln1.float()[:, None]).to(B), wo)),
               fp8=(comp(fp8), base + put(ln1, torch.ones(1, dtype=B), u8(wa), sa, u8(wb), sb)))
    r = torch.rsqrt(x.float().pow(2).mean(1, keepdim=True) + eps)
    h = x.float() * ln1.float()  # the kernel rounds x * ln1 to FP8 and applies r to the product
    ref, full = [h @ qkv.float() * r, o.float() @ wo.float()], [F8.matmul_x8(h, wa, sa) * r, F8.matmul_x8(o, wb, sb)]
    rel = lambda y, z: float((y - z).norm() / z.norm())  # noqa: E731
    for k, (f, args) in fns.items():
        t = time.time()
        q, kv, z = (v.cpu().float() for v in f(*args))
        # kv, and z - x for o_proj (rounded to bf16 with x in it)
        print(f"[r{rank}] {k}: compiled in {time.time() - t:.0f} s; v against FP32 {rel(kv[:, kvw // 2:], ref[0][:, -kvw // 2:]):.3e}, against "
              f"FP8 host {rel(kv[:, kvw // 2:], full[0][:, -kvw // 2:]):.3e}; o_proj {rel(z.t() - x.float(), ref[1]):.3e}, "
              f"{rel(z.t() - x.float(), full[1]):.3e}; finite {all(bool(v.isfinite().all()) for v in (q, kv, z))}", flush=True)
    sync = lambda: dist.all_reduce(torch.zeros(1))  # noqa: E731
    for k in ("bf16", "fp8", "fp8", "bf16"):
        f, args = fns[k]
        time.sleep(8)
        sync()
        ms, pend, t0 = [], collections.deque(), time.perf_counter()
        while time.perf_counter() - t0 < 18:
            t = time.perf_counter()
            for _ in range(40):
                pend.append(f(*args)[0])
                if len(pend) > 4:
                    pend.popleft().reshape(-1)[:1].cpu()
            ms.append(1e3 * (time.perf_counter() - t) / 40)
        print(f"[r{rank}] {k}: rested {ms[0]:.3f} ms, sustained {statistics.median(ms[-15:]):.3f} ms, {len(ms) * 40} launches", flush=True)


if __name__ == "__main__":
    from ..neuron.launch import spawn

    v = sys.argv[1:] + ["18", "2340"][len(sys.argv) - 2:]
    sys.exit(spawn(_main, [0, 1, 2, 3], 29873, (v[0], int(v[1]), int(v[2]))))
