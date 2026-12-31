"""Tensor-parallel Cosmos3 MoT backbone on one trn2 chip (TP=4 over the 4 LNC=2 logical cores).

Every rank holds its shard of all 36 layers (8 of 32 Q heads, 2 of 8 KV heads, 3072 of 12288 FFN features,
for both the und and the gen pathway: ~7 GiB BF16) and the same compiled graphs:

  und_g   (x [Ub, H], cos, sin, PathW)                      -> x, k, v      causal und layer (prefill)
  gen_g   (x [Nb, H], cos, sin, und_k, und_v, kmask, PathW) -> x            gen layer over [und ; gen] keys
  gen_smp_g (x, den, cos, ..., PathW)                       -> x, den       gen_g, sampled attention kernel (long calls, opt-in)
  gen_split_g (x [Nb / tp, H], den, cos, ..., SplitW)       -> x, den       the same on this rank's tokens (long calls, opt-in)
  gen_grp (x, cos, sin, kmask, *(und_k, und_v, PathW) per layer) -> x        GEN_GROUP gen layers, small calls (opt-in)
  dec_g   (x [1, H], cos, sin, pos, k_cache, v_cache, PathW)-> x            und layer, one token, KV cache in place
  head_g  (h [1, H], norm, lm_head shard)                   -> logits [V]   vocab-split head + all-gather
  in_g    (rows [Nb, 192 + 2], t_emb, proj_in w, b)         -> x [Nb, H]    gen input tokens from patches (opt-in)
  out_g   (h [Nb, H], norm, proj_out w, b)                  -> [Nb, 192]    gen final norm + proj_out (opt-in)

One graph per (kind, shape bucket) is compiled once and called for every layer with that layer's weights.
The only collectives are the FP32 all-reduces after the row-parallel o_proj / down_proj (2 per layer; BF16
in long gen calls with COSMOS3_GEN_AR_BF16=1), the head's all-gather, and in token-split long calls (GEN_SPLIT) one
all-gather of K and V per layer instead of the reduces, one of the prompt's K and V per prompt and one of the tokens at
the end. Rank 0 drives: it broadcasts each command over the gloo world group and every rank runs
the same graph sequence, so the in-graph collectives line up.

Diffusion: the und K/V of a prompt are kept on the device under a key (``und`` returns a handle) and every
denoising step's gen pass reads them, so the und tower runs once per prompt instead of once per step.
"""

from __future__ import annotations

import os
import time
from collections import OrderedDict, deque
from functools import partial
from typing import NamedTuple

import torch
import torch._dynamo
import torch.distributed as dist

from ..model import core as C
from ..model.config import Cosmos3Config
from ..model.weights import GEN, UND, Source, load_path

BF16 = torch.bfloat16
UND_BUCKETS = (128, 256, 512, 1024, 2048)
GEN_BUCKETS = (128, 256, 512, 1024, 2048)
# Above the last bucket, gen lengths round up to a multiple of GEN_ALIGN (one compile per distinct size, cached on
# disk): 480p x 93 frames = 9360 tokens runs at 9472 (2.66 s/call) instead of a 10240 bucket (3.03 s/call).
GEN_ALIGN = 256
GEN_MAX = 16384
GEN_MAX_NKI = 22528  # with the attention kernel, whose scores never reach HBM: 720p x 93 frames = 22080 tokens
Q_CHUNK = 1024  # gen attention query chunk (1024 / 2048 / 4096 measured equal at 93 frames)
CTX_BUCKETS = (512, 1024, 2048, 4096)  # Reasoner KV cache lengths
KV_SLOTS = 4  # und K/V sets kept for diffusion (cond + uncond of 2 prompts)
# decode layers per compiled graph (C=1 decode p50: 1 -> 15.8 ms/token, 6 -> 12.5, 12 -> 11.5, 36 -> 11.7)
DEC_GROUP = 12
# With COSMOS3_GEN_ATTN_NKI=1, gen calls of at most GEN_SMALL padded tokens run GEN_GROUP layers per compiled graph, with
# the attention kernel if GEN_SMALL_NKI, else with core.attend. Longer calls keep one launch per layer and the kernel.
# Medians on the device, ms per call at 256p / 480p (cond): core.attend 1 layer per launch 32.4 / 52.6, 12 layers
# 28.4 / 53.5; kernel 1 layer 36.5 / 48.4, 12 layers 28.4 / 46.4.
GEN_SMALL = 512
GEN_GROUP = 12
GEN_SMALL_NKI = True
# With COSMOS3_GEN_ATTN_NKI=1, gen calls above GEN_SAMPLED_MIN padded tokens take gen_attn_sampled_nki.py: three
# matmuls instead of five, correct while every softmax row sum stays <= DEN_LIMIT. ``TPEngine.gen`` checks that and else computes the call
# again with the exact kernel.
GEN_SAMPLED_MIN = 2048
DEN_LIMIT = 1.0e30
DEN_NEAR = 1.0e20  # with two own-query kernels: a layer above this takes the wider one before it overflows (``switch_layers``)
# NRT queues at most ~63 executions per core: wait on the output of the launch LAG back (never the newest), which
# bounds the queue without draining it (method from glm5_flash's engine). 12 overflowed in ar_prefill.
LAG = 4
IN_BUFS = 4  # padded lengths whose input buffers (host) are kept


def wait(t) -> None:
    while isinstance(t, (tuple, list)):
        t = t[0]
    t.reshape(-1)[:1].cpu()


def bucket(n: int, buckets, align: int = 0, max_len: int = 0) -> int:
    for b in buckets:
        if n <= b:
            return b
    if align and n <= max_len:
        return -(-n // align) * align
    raise ValueError(f"length {n} exceeds the largest bucket {max(buckets[-1], max_len)}")


# Sum the two per-layer all-reduces of long gen calls (above GEN_SMALL padded tokens) in BF16: half the bytes, but it
# rounds at every ring hop instead of once. Opt-in, a trade of accuracy for time.
GEN_AR_BF16 = os.environ.get("COSMOS3_GEN_AR_BF16", "0") == "1"


# Gen attention as one NKI kernel (gen_attn_nki.py) instead of core.attend's materialized FP32 scores. Opt-in.
GEN_ATTN_NKI = os.environ.get("COSMOS3_GEN_ATTN_NKI", "0") == "1"


# With both flags, the calls that take the sampled kernel keep each token on one rank only: norms, projections, attention
# queries and MLP run on Nb / tp tokens with the full gen weights. One all-gather of K and V per layer takes the place of the two
# all-reduces. Costs 13.9 GB more weights per rank at TP=4, about 21 of 24 GB with all shards; COSMOS3_GEN_SPLIT=0 leaves it out where
# something else needs that memory (the VAE decoder, for example).
GEN_SPLIT = GEN_ATTN_NKI and GEN_AR_BF16 and os.environ.get("COSMOS3_GEN_SPLIT", "1") == "1"

# The seven linear layers of the token-split layers in FP8 x FP8 (mlp_fp8_nki.py, linear_fp8_nki.py), for every long call. The value is the directory of nvidia/Cosmos3-Nano-FP8, which gives the
# calibrated scales of activations; the weights are quantized from the model's own, with one scale per output channel. The full weights of a rank are then
# held in FP8 only (7 GB instead of 13.9). Opt-in, a trade of accuracy for time.
GEN_FP8 = os.environ.get("COSMOS3_GEN_FP8", "") if GEN_SPLIT else ""


# With COSMOS3_GEN_FP8 the token-split layers take the own-query attention in its faster form (gen_attn_own3_nki.py: same result up to rounding,
# row sums on VectorE, one softmax shift per block of 512 queries).
def _make_gen_attn():
    """(exact attention, sampled attention, own-query attention, MLP) kernels, built at import time: defining an nki.jit kernel while dynamo traces fails."""
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from . import gen_attn_nki, gen_attn_own3_nki, gen_attn_own_nki, gen_attn_sampled_nki, mlp_nki

    fs = (gen_attn_nki.gen_attn, gen_attn_sampled_nki.gen_attn, (gen_attn_own3_nki if GEN_FP8 else gen_attn_own_nki).gen_attn, mlp_nki.mlp)
    return tuple(wrap_nki(nki.jit(f))[2] for f in fs)


_GEN_ATTN, _GEN_ATTN_SAMPLED, _GEN_ATTN_OWN, _GEN_MLP = _make_gen_attn() if GEN_ATTN_NKI else (None,) * 4


def _make_gen_attn_wide():
    """With COSMOS3_GEN_FP8: the own-query attention with one softmax shift per query (gen_attn_own2_nki.py). It is slower than the one with a
    shift per block, but its row sums do not grow with the spread of the maxima in a block. Layers whose spread is too large take it (``switch_layers``)."""
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from . import gen_attn_own2_nki

    return wrap_nki(nki.jit(gen_attn_own2_nki.gen_attn))[2]


_GEN_ATTN_WIDE = _make_gen_attn_wide() if GEN_FP8 else None


def switch_layers(sums: list[float], wide: set[int]) -> str:
    """What to do after a token-split call whose largest row sums, per layer over all ranks, are ``sums`` (NaN counts as an overflow). ``wide``: the
    layers that take the kernel with a shift per query; it only grows. "ok": the output is right. "again": the first layer that overflowed was
    added to ``wide``, run the call again (later layers may only have had its NaN as input). "exact": a layer of ``wide`` itself overflowed."""
    first = next((i for i, d in enumerate(sums) if not d <= DEN_LIMIT), len(sums))
    wide |= {i for i, d in enumerate(sums[:first]) if d > DEN_NEAR}
    if first == len(sums):
        return "ok"
    if first in wide:
        return "exact"
    wide.add(first)
    return "again"


def _make_mlp8():
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from . import mlp_fp8_nki

    return wrap_nki(nki.jit(mlp_fp8_nki.mlp))[2]


_GEN_MLP8 = _make_mlp8() if GEN_FP8 else None


def _make_linear8():
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from . import linear_fp8_nki

    return wrap_nki(nki.jit(linear_fp8_nki.linear))[2]


# q / k / v and o_proj of the same layers in FP8 x FP8 too (linear_fp8_nki.py)
_GEN_LIN8 = _make_linear8() if GEN_FP8 else None


def gen_attn_self_test(comp, dev, nq: int, nkv: int, hd: int, N: int = 1024, Ub: int = 128) -> float:
    """One launch of the attention kernel on fixed inputs against FP32 ``C.attend`` on the host. Row maxima reach
    several hundred, as on real activations; the last keys are padding whose values must not leak. Raises on a
    mismatch."""
    from .gen_attn_nki import MASKED

    g = torch.Generator().manual_seed(0)
    M = Ub + N
    q = torch.randn(N, nq, hd, generator=g).to(BF16)
    q[: N // 2] *= 90
    k, v = (torch.randn(M, nkv, hd, generator=g).to(BF16) for _ in range(2))
    keep = torch.arange(M) < M - 100
    k[~keep], v[~keep] = 7.0, 100.0
    bias = torch.where(keep, 0.0, MASKED).to(torch.float32)[:, None]
    args = (q.reshape(N, nq * hd).t().contiguous(), k.reshape(M, nkv * hd).t().contiguous(), v.reshape(M, nkv * hd),
            bias)
    o = comp(lambda *a: _GEN_ATTN(*a))(*[t.to(dev) for t in args]).cpu().t().float()
    ref = C.attend(q.float(), k.float(), v.float(), keep[None]).reshape(N, nq * hd)
    err = float((o - ref).norm() / ref.norm())
    if not err < 5e-3:  # NaN fails too
        raise RuntimeError(f"NKI gen attention self-test failed: relative error {err:.3e} against FP32 (limit 5e-3); "
                           f"kernel {o[0, :4].tolist()}, reference {ref[0, :4].tolist()}")
    return err


def gen_attn_sampled_self_test(comp, dev, nq: int, nkv: int, hd: int, N: int, Ub: int) -> float:
    """The sampled kernel at the shape about to be used, twice, on fixed inputs whose last 100 tokens are padding.
    1. Rows it must get right (against FP32 ``C.attend`` on the host) without raising the alarm: random ones, one whose
       largest key lies about 100 above the sampled ones, and a padded one that overflows.
    2. The overflowing row as a real query: the row-sum output must exceed DEN_LIMIT.
    Raises on a failure. On "meta" tensors it only traces the graph."""
    from .gen_attn_nki import MASKED

    g = torch.Generator().manual_seed(0)
    M, n = Ub + N, N - 100
    q = torch.randn(N, nq, hd, generator=g).to(BF16)
    q[: N // 2] *= 30
    k, v = (torch.randn(M, nkv, hd, generator=g).to(BF16) for _ in range(2))
    keep = torch.arange(M) < M - 100
    k[~keep], v[~keep] = 7.0, 100.0
    peak = k[Ub + 5].repeat_interleave(nq // nkv, 0)  # not in the sample
    q[3], q[N - 1] = 12 * peak, 40 * peak
    bias = torch.where(keep, 0.0, MASKED).to(torch.float32)[:, None].to(dev)
    kT, vd = k.reshape(M, nkv * hd).t().contiguous().to(dev), v.reshape(M, nkv * hd).to(dev)
    fn = comp(lambda *a: _GEN_ATTN_SAMPLED(*a))
    run = lambda: fn(q.reshape(N, nq * hd).t().contiguous().to(dev), kT, vd, bias)  # noqa: E731
    o, den = run()
    if den.device.type == "meta":
        return 0.0
    o, den = o.cpu().t().float()[:n], den.cpu()
    ref = C.attend(q[:n].float(), k.float(), v.float(), keep[None], q_chunk=1024).reshape(n, nq * hd)
    err, spike = (float((o[i] - ref[i]).norm() / ref[i].norm()) for i in (slice(None), 3))
    q[N // 2] = 40 * peak
    trip = run()[1].cpu()
    if not (err < 5e-3 and spike < 2e-2 and bool((den <= DEN_LIMIT).all())) or bool((trip <= DEN_LIMIT).all()):
        msg = (f"sampled gen attention self-test failed at {N} x {M}: relative error {err:.3e} (limit 5e-3), of the "
               f"peaked row {spike:.3e} (limit 2e-2), largest row sum {float(den.max()):.3e} (limit {DEN_LIMIT:.0e}), "
               f"with an overflowing row {float(trip.max()):.3e} (must be above it); kernel {o[0, :4].tolist()}, reference {ref[0, :4].tolist()}")
        print(msg, flush=True)
        raise RuntimeError(msg)
    return err


def _ar(t):
    import torch.distributed._functional_collectives as fc

    return fc.all_reduce(t.to(torch.float32), "sum", dist.group.WORLD).to(t.dtype)


def _ar_native(t):
    import torch.distributed._functional_collectives as fc

    return fc.all_reduce(t, "sum", dist.group.WORLD)


def gen_ar(nb: int):
    """The all-reduce of a gen layer padded to ``nb`` tokens. Small calls stay FP32: the reduce is not what bounds them."""
    return _ar_native if GEN_AR_BF16 and nb > GEN_SMALL else _ar


def _gather(t):
    """t [n, ...] of every rank -> [tp * n, ...], by rank."""
    import torch.distributed._functional_collectives as fc

    return fc.all_gather_tensor(t.contiguous(), 0, dist.group.WORLD)


def own_test_rows(n: int, S: int, tp: int, own3: bool = False) -> tuple[int, slice, int, list[int]]:
    """For the self-test of the own-query kernel at n queries and S + tp * n keys: how many of the last queries to mask (at most half
    of the last block of up to 512), the real rows of that block, a generated key that the kernel's sample does not hold, and the sample.
    ``own3``: for gen_attn_own3_nki.py, which samples 128 generated keys only."""
    N, last = tp * n, (n - 1) // 512 * 512
    pad = min(100, (n - last) // 2)
    # as in the kernels: whole 128-key tiles from 0 to S, then every stride-th generated key
    stride = N // 128 if own3 else min(32, N // 128)
    seen = {a + i for a in range(0, S, 128) for i in range(128)}
    seen |= {S + min(a, N - 128 * stride) + stride * i for a in range(0, N - 128 * stride + 1 if own3 else N, 128 * stride) for i in range(128)}
    return pad, slice(last, n - pad), next(key for key in range(S, S + N - 100) if key not in seen), sorted(seen)


def gen_attn_own_self_test(comp, dev, nq: int, nkv: int, hd: int, n: int, tp: int, Ub: int, eps: float, kernel=None) -> float:
    """``gen_attn_sampled_self_test`` for the own-query kernel: n raw queries (it does their QK norm and RoPE), all nq / nkv heads,
    Ub + tp * n keys, against FP32 ``core`` math on the host."""
    from .gen_attn_nki import MASKED

    if eps != 1e-6:
        raise ValueError(f"gen_attn_own_nki.py has rms_norm_eps 1e-6 built in, the config says {eps}")
    g = torch.Generator().manual_seed(0)
    pad, tail, key, sample = own_test_rows(n, Ub, tp, own3=kernel is None and bool(GEN_FP8))
    M, real = Ub + tp * n, n - pad
    q = torch.randn(n, nq, hd, generator=g) * torch.logspace(1, -1, n)[:, None, None]  # the kernel divides the norms out
    k, v = (torch.randn(M, nkv, hd, generator=g).to(BF16) for _ in range(2))
    keep = torch.arange(M) < M - 100
    k[~keep], v[~keep] = 7.0, 100.0
    k[key] *= hd**0.5 / k[key].float().norm(dim=-1, keepdim=True)  # so that the peaks below do not depend on the draw
    f = (torch.arange(n) + 7)[:, None] * C.rope_inv_freq(hd, 1e4)
    cos, sin = (t.repeat(1, 2).to(BF16) for t in (f.cos(), f.sin()))
    # |q| after the QK norm: about 26 sqrt(hd), so a query along a key scores about 300 and a random one at most about 130
    qn = (26 * (0.5 + (torch.arange(hd) * 7 % hd) / hd)).to(BF16)

    def peaked(i, share):  # raw query i that ends up along ``key``, which is not in the sample (share 1), or partly
        y = C.apply_rope(k[key:key + 1].float(), cos[i:i + 1].float(), -sin[i:i + 1].float())[0] / qn.float()
        y, e = (t / t.norm(dim=-1, keepdim=True) for t in (y.repeat_interleave(nq // nkv, 0), q[i]))
        return share * y + (1 - share**2) ** 0.5 * e

    # row 3 is safe by construction: per head, the share that puts its score of ``key`` closest to 105 above the smallest of the largest
    # sampled scores in its block of up to 512 queries, whose shift the whole block takes in gen_attn_own3_nki.py (the alarm is at about 134)
    sample = torch.tensor([j for j in sample if keep[j]])
    tries = torch.stack([peaked(3, i / 64) for i in range(65)]).to(BF16).float()  # [65, nq, hd]
    y = C.apply_rope(C.rmsnorm(tries, qn.float(), eps), cos[3:4].float(), sin[3:4].float())
    ks = k[torch.cat([torch.tensor([key]), sample])].float().repeat_interleave(nq // nkv, 1)  # [1 + sampled, nq, hd]
    score = torch.einsum("thd,khd->thk", y, ks) / hd**0.5
    first = slice(0, min(512, real))
    others = C.apply_rope(C.rmsnorm(q[first].to(BF16).float(), qn.float(), eps), cos[first].float(), sin[first].float())
    low = (torch.einsum("nhd,khd->nhk", others, ks[1:]) / hd**0.5).amax(2)
    low = low[torch.arange(low.shape[0]) != 3].amin(0)  # [nq]
    best = (score[:, :, 0] - torch.minimum(score[:, :, 1:].amax(2), low) - 105).abs().argmin(0)
    q[3] = tries[best, torch.arange(nq)]
    if pad:
        q[n - 1] = peaked(n - 1, 1.0)
    turn = lambda t: t.reshape(t.shape[0], -1).t().contiguous().to(BF16).to(dev)  # noqa: E731
    mask = lambda m: torch.where(m, 0.0, MASKED).to(torch.float32)[:, None].to(dev)  # noqa: E731
    rest = (turn(k), v.reshape(M, nkv * hd).to(dev), mask(keep), mask(torch.arange(n) < real), turn(cos), turn(sin), qn.to(dev))
    kernel = kernel or _GEN_ATTN_OWN
    fn = comp(lambda *a: kernel(*a))
    o, den = fn(turn(q), *rest)
    if den.device.type == "meta":
        return 0.0
    # The host computes every 16th row, the peaked one and the whole last block; all rows would take minutes at 480p x 189 frames. The
    # overall error is that of every 16th row alone, so that each block of up to 512 counts by its size.
    rows = sorted({*range(0, real, 16), 3, *range(tail.start, tail.stop)})
    at, first, even = torch.tensor(rows), rows.index(tail.start), torch.tensor([j for j, row in enumerate(rows) if row % 16 == 0])
    o, den = o.cpu().t().float()[at], den.cpu()

    def host(dt):  # QK norm and RoPE in ``dt``, the attention in FP32
        y = C.apply_rope(C.rmsnorm(q[at].to(BF16).to(dt), qn.to(dt), eps), cos[at].to(dt), sin[at].to(dt)).float()
        return C.attend(y, k.float(), v.float(), keep[None], q_chunk=512).reshape(len(rows), nq * hd)

    ref = host(torch.float32)
    rel = lambda y, i=slice(None): float((y[i] - ref[i]).norm() / ref[i].norm())  # noqa: E731
    core = rel(host(BF16), even)  # what core's own BF16 rounding costs on these inputs
    err, spike, last = rel(o, even), rel(o, rows.index(3)), rel(o, slice(first, None))  # tail: the short last block
    q[n // 2] = peaked(n // 2, 1.0)
    trip = fn(turn(q), *rest)[1].cpu()
    top = 1.1 * core + 2e-3
    if not (err < top and spike < 5e-2 and last < 2 * top and bool((den <= DEN_LIMIT).all())) or bool((trip <= DEN_LIMIT).all()):
        msg = (f"own-query gen attention self-test failed at {n} x {M}: relative error {err:.3e} (limit 1.1 x core's {core:.3e} + 2e-3), of "
               f"the peaked row {spike:.3e} (limit 5e-2), of the last block {last:.3e} (limit twice the first), largest row sum "
               f"{float(den.max()):.3e} (limit {DEN_LIMIT:.0e}), with an overflowing row {float(trip.max()):.3e} (must be above it); "
               f"kernel {o[0, :4].tolist()}, reference {ref[0, :4].tolist()}")
        print(msg, flush=True)
        raise RuntimeError(msg)
    return err


def split_lengths(N: int, U: int, tp: int) -> tuple[int, int]:
    """(n, S) of a token-split call with N generated and U prompt tokens: n = N / tp own tokens, rounded up to the multiple of 4 the
    attention kernel takes, and S >= U prompt rows, which fill the keys up to a multiple of 128: S + tp n = (U + tp n) rounded up."""
    n = -(-N // (4 * tp)) * 4
    return n, -(-(U + tp * n) // 128) * 128 - tp * n


def split_self_test(comp, dev, rank: int, tp: int, n: int, width: int, ln2, wm, eps: float, sm=None) -> float:
    """The two parts a token-split layer adds, at the shapes about to be used: the K/V all-gather of [n, width] must arrive
    exactly (each rank knows what the others send), and the MLP kernel must agree with FP32 host math on every 16th token
    (with ``sm``, the FP8 kernel with the same quantization on the host).
    Raises on a failure. On "meta" tensors it only traces the graphs."""
    from .mlp_nki import unpack_mlp

    def sent(r):
        return torch.randn(n, width, generator=torch.Generator().manual_seed(1000 + r)).to(BF16)

    msg = []
    y = comp(lambda t: _gather(t) * 1.0)(sent(rank).to(dev))
    if y.device.type != "meta":
        y = y.cpu().reshape(tp, n, width)
        msg += [f"all-gather: block from rank {r} is wrong, {y[r, 0, :4].tolist()} for {want[0, :4].tolist()}"
                for r in range(tp) for want in [sent(r)] if not torch.equal(y[r], want)]
    x = (3 * torch.randn(n, ln2.shape[0], generator=torch.Generator().manual_seed(rank))).to(BF16)
    res = 0.37 * x.float() + 1e-3  # the stream the FP8 kernel adds its output to: needs more bits than bf16 has
    if sm is None:
        y = comp(split_mlp)(x.to(dev), ln2, wm)
    else:
        y = comp(lambda *a: _GEN_MLP8(*a))(x.t().contiguous().to(dev), res.t().contiguous().to(dev), ln2, wm, sm)
    err = 0.0
    if y.device.type != "meta":
        xs, y = x[::16].float(), (y.cpu() if sm is None else y.cpu().t() - res)[::16].float()
        if sm is None:
            w = C.PathW(*[None] * 8, *[t.float() for t in unpack_mlp(wm.cpu())])
            d = C.mlp(C.rmsnorm(xs, ln2.cpu().float(), eps), w)
        else:
            from .mlp_fp8_nki import host_mlp

            d = host_mlp(xs, ln2.cpu(), wm.cpu(), sm.cpu(), eps)
        err = float((y - d).norm() / d.norm())
        if not err < 1e-2:  # NaN fails too
            msg.append(f"MLP kernel: relative error {err:.3e} (limit 1e-2), {y[0, :4].tolist()} for {d[0, :4].tolist()}")
    if msg:
        msg = f"token-split self-test failed on rank {rank} at {n} tokens: " + "; ".join(msg)
        print(msg, flush=True)
        raise RuntimeError(msg)
    return err


def linear8_self_test(comp, dev, rank: int, n: int, w: "SplitW", eps: float) -> float:
    """The FP8 projection kernel in both forms (input norm + q / k / v; o_proj) at the shapes and with the weights of a layer, on fixed inputs,
    against ``fp8.matmul_x8`` on the host for every 16th token. Raises on a failure. On "meta" tensors it only traces the graphs."""
    from ..model.fp8 import matmul_x8
    from .linear_fp8_nki import EPS, unpack_linear

    if eps != EPS:
        raise ValueError(f"linear_fp8_nki.py has rms_norm_eps {EPS} built in, the config says {eps}")
    x = 3 * torch.randn(n, w.ln1.shape[0], generator=torch.Generator().manual_seed(100 + rank))
    x = (x * torch.logspace(-1, 1, n)[:, None]).to(BF16)
    xT, worst = x.t().contiguous(), 0.0
    res = x.float() * 0.37 + 1e-3  # the stream o_proj adds to: needs more bits than bf16 has
    for name, xk, by, q, s in (("q / k / v", x.t().float().contiguous(), w.ln1, w.wqkv, w.sqkv), ("o_proj", xT, res.t().contiguous(), w.wo, w.so)):
        norm = by is w.ln1
        a, b = comp(lambda *a: _GEN_LIN8(*a))(xk.to(dev), by.to(dev), q, s)
        if a.device.type == "meta":
            continue
        a, b, xs = a.cpu().t()[::16], b.cpu().t()[::16], x[::16].float()
        r = torch.rsqrt(xs.pow(2).mean(1, keepdim=True) + eps) if norm else 1.0
        d = matmul_x8(xs * by.cpu().float() if norm else xs, unpack_linear(q.cpu()).contiguous().view(torch.float8_e4m3fn), s.cpu()) * r
        if norm:
            y = torch.cat([a, b], 1).float()
        else:
            y = a - res[::16]
            if not torch.equal(a.to(BF16), b):
                msg = f"FP8 o_proj kernel self-test failed on rank {rank} at {n} tokens: its BF16 output is not its FP32 output rounded, {b[0, :4].tolist()} for {a[0, :4].tolist()}"
                print(msg, flush=True)
                raise RuntimeError(msg)
        err = float(((y - d).norm(dim=1) / d.norm(dim=1)).max())
        if not err < 1e-2:  # NaN fails too
            msg = (f"FP8 {name} kernel self-test failed on rank {rank} at {n} tokens: relative error of the worst token {err:.3e} (limit 1e-2), "
                   f"kernel {y[0, :4].tolist()}, reference {d[0, :4].tolist()}")
            print(msg, flush=True)
            raise RuntimeError(msg)
        worst = max(worst, err)
    return worst


# ----------------------------------------------------------------------------------------- graph bodies
# Module-level pure functions: dynamo caches one graph per input-shape signature.


def und_body(x, cos, sin, ln1, wq, wk, wv, qn, kn, wo, ln2, wg, wu, wd, *, hd: int, eps: float, tp: int):
    w = C.PathW(ln1, wq, wk, wv, qn, kn, wo, ln2, wg, wu, wd)
    return C.und_layer(x, w, cos, sin, hd, eps, ar=_ar if tp > 1 else None)


def gen_body(x, cos, sin, und_k, und_v, kmask, ln1, wq, wk, wv, qn, kn, wo, ln2, wg, wu, wd, *, hd: int, eps: float,
             tp: int, q_chunk: int, nki: bool = False):
    w = C.PathW(ln1, wq, wk, wv, qn, kn, wo, ln2, wg, wu, wd)
    ar = gen_ar(x.shape[0]) if tp > 1 else None
    if nki:
        return gen_layer_nki(x, w, cos, sin, hd, eps, und_k, und_v, kmask, ar)
    return C.gen_layer(x, w, cos, sin, hd, eps, und_k, und_v, kmask, ar=ar, q_chunk=q_chunk)


def gen_sampled_body(x, den, cos, sin, und_k, und_v, kmask, ln1, wq, wk, wv, qn, kn, wo, ln2, wg, wu, wd, *, hd: int,
                     eps: float, tp: int):
    """``gen_body`` with the sampled kernel. ``den`` [layers] FP32: the largest softmax row sums of the last layers, newest
    last; this layer's is shifted in."""
    top = []

    def kernel(*a):
        o, d = _GEN_ATTN_SAMPLED(*a)
        top.append(d.amax().reshape(1))
        return o

    w = C.PathW(ln1, wq, wk, wv, qn, kn, wo, ln2, wg, wu, wd)
    x = gen_layer_nki(x, w, cos, sin, hd, eps, und_k, und_v, kmask, gen_ar(x.shape[0]) if tp > 1 else None, kernel)
    return x, torch.cat([den[1:], top[0]])


class SplitW(NamedTuple):
    """The gen weights of one layer for a rank that holds whole tokens: all heads and all FFN features."""

    wqkv: torch.Tensor  # [H, tp * (nq + 2 nkv) * hd]: wq of all heads, then wk, then wv; ln1 multiplied into the rows
    qn: torch.Tensor  # [hd]
    kn: torch.Tensor  # [hd]
    wo: torch.Tensor  # [H, H]
    ln2: torch.Tensor  # [H]; for the FP8 MLP times its input scale, FP32
    wm: torch.Tensor  # [I, 3 H] = mlp_nki.pack_mlp(wg, wu, wd); for the FP8 MLP mlp_fp8_nki.pack of its bytes, uint8
    sm: torch.Tensor | None = None  # FP8 MLP: [2 I + H] FP32 scales (mlp_fp8_nki.quantize)
    # FP8 projections: wqkv [out, H] (without ln1) and wo [H, H] are then linear_fp8_nki.pack_linear's bytes as uint8
    ln1: torch.Tensor | None = None  # [H]
    sqkv: torch.Tensor | None = None  # [out] FP32, one scale per output channel
    so: torch.Tensor | None = None  # [H] FP32

    @classmethod
    def of(cls, shards: list[C.PathW], a_scale: float | None = None) -> "SplitW":
        """``a_scale``: MLP in FP8, with this input scale of down_proj from the FP8 checkpoint."""
        from .mlp_nki import pack_mlp

        w = shards[0]
        cat = lambda f, dim: torch.cat([getattr(s, f) for s in shards], dim)  # noqa: E731
        wqkv = torch.cat([cat(f, 1) for f in ("wq", "wk", "wv")], 1)
        attn = (wqkv.to(torch.float32) * w.ln1.to(torch.float32)[:, None]).to(wqkv.dtype), w.qn, w.kn, cat("wo", 0)
        ffn = cat("wg", 1), cat("wu", 1), cat("wd", 0)
        if a_scale is None:
            return cls(*attn, w.ln2, pack_mlp(*ffn))
        from .mlp_fp8_nki import quantize

        from ..model.fp8 import per_channel
        from .linear_fp8_nki import pack_linear

        (q, sq), (o, so) = per_channel(wqkv), per_channel(attn[3])
        return cls(pack_linear(q).view(torch.uint8), w.qn, w.kn, pack_linear(o).view(torch.uint8), *quantize(w.ln2, *ffn, a_scale), w.ln1, sq, so)


def split_project(x, w: SplitW, kvw: int, eps: float):
    """Own tokens x [n, H] -> q [n, nq hd], k, v [n, kvw = nkv hd] of all heads; q and k before their norm and RoPE, v final.

    The input norm is r * x * ln1 (r [n, 1]: 1 / rms of each token). ln1 is inside the weight; v takes r after its projection; q and k
    need none, because their own norm divides it out (up to eps)."""
    r = torch.rsqrt(x.to(torch.float32).pow(2).mean(-1, keepdim=True) + eps)
    y = x @ w.wqkv
    c = y.shape[1] - 2 * kvw
    return y[:, :c], y[:, c:c + kvw], (y[:, c + kvw:] * r).to(x.dtype)


def norm_rope(t, w, cos, sin, eps: float):
    """QK norm and RoPE of t [n, heads * hd]."""
    return C.apply_rope(C.rmsnorm(t.reshape(t.shape[0], -1, w.shape[0]), w, eps), cos, sin).reshape(t.shape)


def split_mlp(x, ln2, wm, *add):
    """MLP(norm(x)) of the own tokens with the kernel, plus ``add``, summed in FP32 and rounded once."""
    y = _GEN_MLP(x.t().contiguous(), ln2, wm)
    s = (y[0].to(torch.float32) + y[1].to(torch.float32)).t()
    for t in add:
        s = s + t.to(torch.float32)
    return s.to(x.dtype).contiguous()


def split_finish(x, o, w: SplitW):
    """``C.finish_layer`` of the own tokens; o [n, nq hd]: their attention outputs. The residual stream is rounded once per layer
    instead of twice: x + o_proj is rounded only for the MLP's input."""
    o = o @ w.wo
    return split_mlp(x + o, w.ln2, w.wm, x, o)


def gen_split_body(x, den, cos, sin, und_k, und_v, kmask, qmask, cosT, sinT, *w, hd: int, eps: float, tp: int, attn=None):
    """``gen_sampled_body`` on this rank's tokens x [n, H], with their cos, sin [n, hd] (and transposed) and
    qmask [n, 1] (kmask's rows; ``split_lengths``). und_k, und_v [S, nkv hd]: all KV heads (``und_all_body``)."""
    w = SplitW(*w)
    kvw = und_k.shape[1]
    if w.sqkv is not None:
        return gen_split8_body(x, den, cos, sin, und_k, und_v, kmask, qmask, cosT, sinT, w, eps, attn or _GEN_ATTN_OWN)
    q, k, v = split_project(x, w, kvw, eps)
    kv = _gather(torch.cat([norm_rope(k, w.kn, cos, sin, eps), v], 1))
    oT, d = _GEN_ATTN_OWN(q.t().contiguous(), torch.cat([und_k, kv[:, :kvw]], 0).t().contiguous(),
                          torch.cat([und_v, kv[:, kvw:]], 0).contiguous(), kmask, qmask, cosT, sinT, w.qn)
    return split_finish(x, oT.t(), w), torch.cat([den[1:], d.amax().reshape(1)])


def gen_split8_body(x32, den, cos, sin, und_k, und_v, kmask, qmask, cosT, sinT, w: SplitW, eps: float, attn):
    """``gen_split_body`` with all seven linear layers in FP8. All kernels are feature-major, and so is the residual stream here: x32 [H, n].
    It stays in FP32 from layer to layer (``stream_in_body``, ``stream_out_body``) and is rounded only as the kernels' input, inside the projection kernel. o_proj's output and the MLP's are added inside their kernels: a rounding of the stream
    itself adds up over the layers. q, k and v leave the kernel with the whole input norm applied."""
    kvw = und_k.shape[1]
    q, kv = _GEN_LIN8(x32, w.ln1, w.wqkv, w.sqkv)
    kv = kv.t()
    kv = _gather(torch.cat([norm_rope(kv[:, :kvw], w.kn, cos, sin, eps), kv[:, kvw:]], 1))
    oT, d = attn(q, torch.cat([und_k, kv[:, :kvw]], 0).t().contiguous(),
                 torch.cat([und_v, kv[:, kvw:]], 0).contiguous(), kmask, qmask, cosT, sinT, w.qn)
    p, p16 = _GEN_LIN8(oT, x32, w.wo, w.so)
    return _GEN_MLP8(p16, p, w.ln2, w.wm, w.sm), torch.cat([den[1:], d.amax().reshape(1)])


def und_all_body(*kv, tp: int, S: int):
    """This rank's und K and V [Ub, nkv, hd] of some layers -> each [S, tp nkv hd]: the first S rows (zeros, which the key mask
    hides, after row Ub), the heads of all ranks. One all-gather."""
    y = torch.stack([t.reshape(t.shape[0], -1)[:S] for t in kv])[None]
    if y.shape[2] < S:
        y = torch.cat([y, y.new_zeros(1, y.shape[1], S - y.shape[2], y.shape[3])], 2)
    y = _gather(y)  # [tp, tensors, S, nkv hd]
    y = y.permute(1, 2, 0, 3).reshape(len(kv), S, -1)
    return tuple(y[i] * 1.0 for i in range(len(kv)))


def gather_body(x):
    """Own tokens [n, H] of every rank -> all tokens, the same bits on every rank."""
    return _gather(x) * 1.0


def stream_in_body(x):
    """Own tokens [n, H] -> ``gen_split8_body``'s residual stream [H, n] FP32."""
    return x.t().to(torch.float32).contiguous()


def stream_out_body(x32):
    """``gather_body`` of that stream, rounded to BF16 here."""
    return _gather(x32.t().to(BF16)) * 1.0


def gen_group_body(x, cos, sin, kmask, *flat, hd: int, eps: float, tp: int, q_chunk: int, nki: bool = False):
    """Consecutive gen layers in one graph (one launch). ``flat``: per layer (und_k, und_v, 11 PathW tensors). Each
    layer consumes its all-reduce outputs before the next collective (TRN2_PITFALLS #1)."""
    for i in range(0, len(flat), 13):
        x = gen_body(x, cos, sin, flat[i], flat[i + 1], kmask, *flat[i + 2:i + 13], hd=hd, eps=eps, tp=tp,
                     q_chunk=q_chunk, nki=nki)
    return x


def gen_plan(nb: int, layers: int, nki: bool, small_nki: bool = GEN_SMALL_NKI, group: int = GEN_GROUP):
    """(attention kernel?, layers per launch) of a gen call padded to ``nb`` tokens. ``nki``: the opt-in flag."""
    if not nki or nb > GEN_SMALL:
        return nki, 1
    return small_nki, group if layers % group == 0 else 1


def gen_layer_nki(x, w, cos, sin, hd, eps, und_k, und_v, kmask, ar, kernel=None):
    """``C.gen_layer`` with the attention kernel. kmask here is its FP32 per-key bias [M, 1] (``TPEngine.gen``).
    ``kernel``: default the exact one."""
    o = attn_nki(*C.project_qkv(x, w, cos, sin, hd, eps), und_k, und_v, kmask, kernel or _GEN_ATTN)
    return C.finish_layer(x, o.t(), w, eps, ar)


def attn_nki(q, k, v, und_k, und_v, kmask, kernel):
    """``kernel`` on q [N, nq, hd] over the keys [und ; gen]; its output is [nq hd, N]."""
    hd = q.shape[2]
    n, nq, _ = q.shape
    kk, vv = torch.cat([und_k, k], 0), torch.cat([und_v, v], 0)
    m, nkv, _ = kk.shape
    return kernel(q.reshape(n, nq * hd).t().contiguous(), kk.reshape(m, nkv * hd).t().contiguous(),
                  vv.reshape(m, nkv * hd).contiguous(), kmask)


def dec_body(x, cos, sin, pos, k_cache, v_cache, ln1, wq, wk, wv, qn, kn, wo, ln2, wg, wu, wd, *, hd: int,
             eps: float, tp: int):
    """One new und token at position ``pos`` ([1] int64): write its K/V into the caches ([ctx, nkv, hd], in
    place), attend over cache rows <= pos."""
    w = C.PathW(ln1, wq, wk, wv, qn, kn, wo, ln2, wg, wu, wd)
    q, k, v = C.project_qkv(x, w, cos, sin, hd, eps)
    k_cache.index_copy_(0, pos, k)
    v_cache.index_copy_(0, pos, v)
    ctx = k_cache.shape[0]
    mask = (torch.arange(ctx, device=x.device) <= pos)[None, :]
    o = C.attend(q, k_cache, v_cache, mask)
    return C.finish_layer(x, o, w, eps, _ar if tp > 1 else None)


def dec_group_body(x, cos, sin, pos, *flat, hd: int, eps: float, tp: int):
    """DEC_GROUP consecutive decode layers in one graph (one launch instead of DEC_GROUP). ``flat``: per layer
    (k_cache, v_cache, 11 PathW tensors). Each layer consumes its all-reduce outputs before the next collective
    (TRN2_PITFALLS #1)."""
    for i in range(0, len(flat), 13):
        x = dec_body(x, cos, sin, pos, *flat[i:i + 13], hd=hd, eps=eps, tp=tp)
    return x


def kv_write_body(k_cache, v_cache, k, v):
    """Prefill K/V rows 0..Ub-1 into the decode caches (in place)."""
    idx = torch.arange(k.shape[0], device=k.device)
    k_cache.index_copy_(0, idx, k)
    v_cache.index_copy_(0, idx, v)
    return k_cache[:1, :1, :1] * 0  # a tiny output keeps the region alive


def head_body(h, row, norm_w, lm_w, *, eps: float, tp: int):
    """Row ``row`` ([1] int64) of h [R, H] -> full-vocab FP32 logits [1, V] (vocab shards, all-gathered)."""
    import torch.distributed._functional_collectives as fc

    h = h.index_select(0, row)
    logits = (C.rmsnorm(h, norm_w, eps) @ lm_w).to(torch.float32)  # [R, V/tp]
    if tp == 1:
        return logits
    g = fc.all_gather_tensor(logits.t().contiguous(), 0, dist.group.WORLD)  # [V, R] (rank-major vocab)
    return g.t()


def in_body(p, t_emb, w, b):
    """Gen input tokens [Nb, H] of vision rows p [Nb, C + 2] = (patch, 1 for a real row, 1 for a noisy token):
    proj_in, plus the call's one timestep embedding on the noisy tokens; padded rows stay 0. The FP32 product is rounded
    before the bias and the sum before the embedding: the host's BF16 order."""
    c = w.shape[0]
    x = (p[:, :c].to(torch.float32) @ w.to(torch.float32)).to(b.dtype) + b
    return x * p[:, c:c + 1] + p[:, c + 1:] * t_emb


def out_body(h, norm_w, w, b, *, eps: float):
    """Final gen norm + proj_out of h [Nb, H] -> BF16 [Nb, C]. The product is summed in FP32 and rounded once before the
    bias, as the host's BF16 matmul does."""
    y = C.rmsnorm(h, norm_w, eps).to(torch.float32) @ w.to(torch.float32)
    return y.to(b.dtype) + b


# Largest relative L2 distance of a head graph from the host math on the first call of each padded length. The BF16 host
# math is itself 2.3e-3 (proj_in) and 3.4e-3 (norm + proj_out) from the unrounded result, so two correct roundings can
# differ by about 5e-3; the device measured 2.6e-3 and 2.9e-3 to 3.8e-3.
HEAD_TOL = 1e-2


class TPEngine:
    """One rank's sharded weights, caches and compiled graphs. All ranks call the same methods in order."""

    split_w: list = []  # SplitW per layer: whole-token gen weights for the long calls (GEN_SPLIT)

    def __init__(self, model: str, rank: int, tp: int, dev=None, layers: int | None = None, log=print,
                 dec_group: int = DEC_GROUP):

        import libtorch_neuronx_lite  # noqa: F401  registers the PrivateUse1 "neuron" device

        self.cfg = cfg = Cosmos3Config.from_json(model)
        assert cfg.tp_ok(tp), tp
        self.rank, self.tp, self.log = rank, tp, log
        self.model, self.vae = model, None  # the VAE decoder is built on the first ``vae_decode``
        self.dec_group = dec_group
        self.dev = dev or torch.device("neuron:0")
        self.L = cfg.num_hidden_layers if layers is None else layers
        src = Source(model)
        import time

        t = time.time()
        self.und_w = [self._to_dev(load_path(src, cfg, i, UND, BF16, tp, rank)) for i in range(self.L)]
        self.gen_w = [self._to_dev(load_path(src, cfg, i, GEN, BF16, tp, rank)) for i in range(self.L)]
        self.split_w = []  # the shards above stay for all other calls
        if GEN_SPLIT and tp == 4:
            from .mlp_nki import EPS

            assert EPS == cfg.rms_norm_eps, (EPS, cfg.rms_norm_eps)
            q8 = Source(GEN_FP8) if GEN_FP8 else None
            keep = ("qn", "kn", "ln1") if GEN_FP8 else ("qn", "kn", "ln2")  # tensors that the own shard already has on the device
            for i, own in enumerate(self.gen_w):
                a = float(q8.get(f"layers.{i}.{GEN['wd']}.input_scale")) if q8 else None
                w = SplitW.of([load_path(src, cfg, i, GEN, BF16, tp, r) for r in range(tp)], a)
                self.split_w.append(SplitW(*[getattr(own, f) if f in keep else None if t is None else t.contiguous().to(self.dev)
                                             for f, t in zip(w._fields, w)]))
        vs = cfg.vocab_size // tp
        self.lm = src.get_slice("lm_head.weight", 0, rank * vs, (rank + 1) * vs).t().to(BF16).contiguous().to(self.dev)
        self.norm_und = src.get("norm.weight").to(BF16).to(self.dev)
        log(f"rank {rank}: loaded {self.L} layers (tp={tp}) in {time.time() - t:.0f}s")

        from libtorch_neuronx_lite.compile.native_backend import register

        torch._dynamo.config.cache_size_limit = 1024
        torch._dynamo.config.recompile_limit = 1024
        torch._dynamo.config.accumulated_recompile_limit = 1 << 20
        comp = partial(torch.compile, backend=register(), fullgraph=True, dynamic=False)
        kw = dict(hd=cfg.head_dim, eps=cfg.rms_norm_eps, tp=tp)
        if _GEN_ATTN is not None:
            t = time.time()
            err = gen_attn_self_test(comp, self.dev, cfg.num_attention_heads // tp, cfg.num_key_value_heads // tp,
                                     cfg.head_dim)
            log(f"rank {rank}: NKI gen attention self-test: relative error {err:.2e} in {time.time() - t:.0f}s")
        self.und_g = comp(partial(und_body, **kw))
        # one compiled function per attention path (False: core.attend, True: the kernel)
        self.gen_gs = {n: comp(partial(gen_body, **kw, q_chunk=Q_CHUNK, nki=n)) for n in (False, True)}
        self.gen_smp_g = comp(partial(gen_sampled_body, **kw))
        self.gen_split_g, self.gather_g = comp(partial(gen_split_body, **kw)), comp(gather_body)
        self.gen_split_wide_g = comp(partial(gen_split_body, **kw, attn=_GEN_ATTN_WIDE)) if _GEN_ATTN_WIDE is not None else None
        self.wide_layers: set[int] = set()  # layers that take it, found by the row sums of the calls so far; the same on every rank
        self.stream_in_g, self.stream_out_g = comp(stream_in_body), comp(stream_out_body)  # GEN_FP8
        self.und_all_gs: dict = {}  # prompt rows S -> compiled ``und_all_body``
        self.gen_grp_gs = {n: comp(partial(gen_group_body, **kw, q_chunk=Q_CHUNK, nki=n)) for n in (False, True)}
        self.gen_small = (GEN_SMALL_NKI, GEN_GROUP)
        self.dec_g = comp(partial(dec_body, **kw))
        self.dec_grp_g = comp(partial(dec_group_body, **kw))
        self.kvw_g = comp(kv_write_body)
        self.head_g = comp(partial(head_body, eps=cfg.rms_norm_eps, tp=tp))
        self.out_g = comp(partial(out_body, eps=cfg.rms_norm_eps))
        self.in_g = comp(in_body)
        if GEN_ATTN_NKI:
            self._load_heads(src)
        # sampled attention: one row sum per layer; the length is the config's, so that graphs do not depend on ``layers``
        self.den0 = torch.zeros(cfg.num_hidden_layers, dtype=torch.float32).to(self.dev)
        self._split_ok: set = set()  # (n, S) of ``split_lengths`` that passed the token-split self-test
        self._comp, self._sampled_ok = comp, set()  # (N, Ub) that passed the self-test
        self._fallback_ok: set = set()  # (N, Ub) whose fallback graphs are loaded
        self.den_seen, self.reruns = 0.0, 0  # largest row sum of this rank's calls, calls computed again
        self.pred: torch.Tensor | None = None  # [N padded, C] prediction rows of the last gen from patches, on the device
        self.und_kv: OrderedDict[str, tuple] = OrderedDict()  # handle -> (per-layer [(k, v)], U, Ub)
        self.gen_geom: dict[str, tuple] = {}  # handle -> (N, cos, sin, key mask) on the device
        # handle -> ((cos, sin), (query mask, cos^T, sin^T), all of the own tokens, und K/V of all heads per layer, key mask)
        self.split_geom: dict[str, tuple] = {}
        self.ar = None  # AR decode state
        self.in_bufs: OrderedDict[int, tuple] = OrderedDict()  # padded length -> (``_rows``' host buffer, N)
        self.row0 = torch.zeros(1, dtype=torch.int64).to(self.dev)
        self._pend: deque = deque()

    def _throttle(self, out):
        self._pend.append(out)
        if len(self._pend) > LAG:
            wait(self._pend.popleft())
        return out

    def _to_dev(self, w: C.PathW) -> C.PathW:
        return C.PathW(*[t.to(self.dev) for t in w])

    # -------------------------------------------------------------------------------- vision heads (opt-in)
    def _load_heads(self, src: Source) -> None:
        """proj_in (w, b) and (final gen norm, proj_out w, b), on the host for ``_check`` and on the device."""
        def get(*names):
            return tuple(src.get(n).to(BF16) for n in names)

        (iw, ib), (norm, ow, ob) = get("proj_in.weight", "proj_in.bias"), get(
            "norm_moe_gen.weight", "proj_out.weight", "proj_out.bias")
        self.in_host, self.out_host = (iw.t().contiguous(), ib), (norm, ow.t().contiguous(), ob)
        self.in_dev, self.out_dev = (tuple(t.to(self.dev) for t in ws) for ws in (self.in_host, self.out_host))
        self._checked: set = set()

    def _check(self, name: str, out: torch.Tensor, host, *args) -> None:
        """Compare a head graph's output with the host math ``host(*args)``, once per graph and padded length: the first
        call of a length compiles its graphs and is never a timed one. A mismatch ends this rank, and with it the run."""
        if (name, out.shape[0]) in self._checked:
            return
        self._checked.add((name, out.shape[0]))
        got, want = out.cpu().float(), host(*[a.cpu() for a in args]).float()
        err = float((got - want).norm() / want.norm())
        self.log(f"rank {self.rank}: {name} graph at {out.shape[0]} tokens: relative L2 distance from the host {err:.2e}")
        if not err <= HEAD_TOL:
            print(f"{name} graph mismatch at {out.shape[0]} tokens: relative L2 {err}\n device {got[0, :8]}\n host {want[0, :8]}",
                  flush=True)
            raise RuntimeError(f"{name} graph differs from the host math: {err} > {HEAD_TOL}")

    def _in_host(self, p: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        w, b = self.in_host
        c = w.shape[0]
        return (p[:, :c] @ w + b) * p[:, c:c + 1] + p[:, c + 1:] * t_emb

    def _out_host(self, h: torch.Tensor) -> torch.Tensor:
        norm, w, b = self.out_host
        return C.rmsnorm(h, norm, self.cfg.rms_norm_eps) @ w + b

    # -------------------------------------------------------------------------------- diffusion backbone
    @staticmethod
    def _pad(t: torch.Tensor, n: int, value=0.0) -> torch.Tensor:
        if t.shape[0] == n:
            return t
        pad = torch.full((n - t.shape[0],) + tuple(t.shape[1:]), value, dtype=t.dtype)
        return torch.cat([t, pad], 0)

    def _rows(self, x: torch.Tensor, Nb: int) -> torch.Tensor:
        """``in_g``'s input [Nb, C + 2] on the device from the vision rows x [N, C + 1]: a column of ones after the patch,
        zero rows after N. Written in one pass into a host buffer kept per padded length; every real row is overwritten, and
        ``.to`` has copied the buffer when it returns. One thread: all ranks do this at the same moment, with more torch
        threads (17) than CPUs (12), and the slowest rank holds up the first all-reduce (5 to 8 ms against 2)."""
        N, c = x.shape[0], x.shape[1] - 1
        host, n = self.in_bufs.pop(Nb, (None, N))
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            if host is None or n != N or host.shape[1] != c + 2:
                host = torch.zeros(Nb, c + 2, dtype=BF16)
                host[:N, c] = 1
            host[:N, :c] = x[:, :c]
            host[:N, c + 1:] = x[:, c:]
            out = host.to(self.dev, copy=True)
        finally:
            torch.set_num_threads(threads)
        self.in_bufs[Nb] = (host, N)
        while len(self.in_bufs) > IN_BUFS:
            self.in_bufs.popitem(last=False)
        return out

    def und(self, handle: str, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """Run the und tower on the prompt (host tensors), keep its per-layer K/V under ``handle``. -> h [U, H]."""
        U = x.shape[0]
        Ub = bucket(U, UND_BUCKETS)
        xd = self._pad(x.to(BF16), Ub).to(self.dev)
        cd, sd = self._pad(cos, Ub, 1.0).to(self.dev), self._pad(sin, Ub).to(self.dev)
        kv = []
        for w in self.und_w:
            xd, k, v = self._throttle(self.und_g(xd, cd, sd, *w))
            kv.append((k, v))
        self.und_kv[handle] = (kv, U, Ub)
        self.und_kv.move_to_end(handle)
        self.split_geom.pop(handle, None)
        while len(self.und_kv) > KV_SLOTS:
            old = self.und_kv.popitem(last=False)[0]
            self.gen_geom.pop(old, None)
            self.split_geom.pop(old, None)
        return xd

    def _sampled_self_test(self, Nb: int, Ub: int) -> None:
        """Once per shape, before the first layer runs at it: that call compiles its graphs and is never a timed one."""
        if (Nb, Ub) in self._sampled_ok:
            return
        cfg = self.cfg
        err = gen_attn_sampled_self_test(self._comp, self.dev, cfg.num_attention_heads // self.tp,
                                         cfg.num_key_value_heads // self.tp, cfg.head_dim, Nb, Ub)
        self._sampled_ok.add((Nb, Ub))
        self.log(f"rank {self.rank}: sampled gen attention self-test at {Nb} x {Ub + Nb}: relative error {err:.2e}")

    def _split_self_test(self, n: int, S: int) -> None:
        if (n, S) in self._split_ok:
            return
        w, cfg = self.split_w[0], self.cfg
        a = gen_attn_own_self_test(self._comp, self.dev, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, n,
                                   self.tp, S, cfg.rms_norm_eps)
        b = "" if _GEN_ATTN_WIDE is None else ", of the one with a shift per query {:.2e}".format(
            gen_attn_own_self_test(self._comp, self.dev, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, n, self.tp, S,
                                   cfg.rms_norm_eps, _GEN_ATTN_WIDE))
        m = split_self_test(self._comp, self.dev, self.rank, self.tp, n, 2 * cfg.num_key_value_heads * cfg.head_dim, w.ln2,
                            w.wm, cfg.rms_norm_eps, w.sm)
        p = linear8_self_test(self._comp, self.dev, self.rank, n, w, cfg.rms_norm_eps) if w.sqkv is not None else 0.0
        self._split_ok.add((n, S))
        self.log(f"rank {self.rank}: token-split self-test at {n} of {S + self.tp * n} tokens: all-gather exact, relative error of the "
                 f"attention kernel {a:.2e}{b}, of the MLP kernel {m:.2e}, of the FP8 projections {p:.2e}")

    def _split_geometry(self, handle: str, cos, sin, N: int) -> tuple:
        """``split_geom`` of a handle from the padded host tables of all tokens, N of them real."""
        from .gen_attn_nki import MASKED

        kv, U, _ = self.und_kv[handle]
        n, S = split_lengths(N, U, self.tp)
        keep = torch.zeros(S + self.tp * n, dtype=torch.bool)
        keep[:U] = True
        keep[S:S + N] = True
        kmask = torch.where(keep, 0.0, MASKED).to(torch.float32)[:, None]
        own = slice(self.rank * n, (self.rank + 1) * n)
        put = lambda t: t.contiguous().to(self.dev)  # noqa: E731
        rows = (put(cos[own]), put(sin[own])), (put(kmask[S:][own]), put(cos[own].t()), put(sin[own].t()))
        if S not in self.und_all_gs:
            self.und_all_gs[S] = self._comp(partial(und_all_body, tp=self.tp, S=S))
        group, flat = GEN_GROUP if self.L % GEN_GROUP == 0 else 1, []
        for i in range(0, self.L, group):
            flat += self._throttle(self.und_all_gs[S](*[t for pair in kv[i:i + group] for t in pair]))
        return (*rows, list(zip(flat[::2], flat[1::2])), kmask.to(self.dev))

    def _ready_fallback(self, Nb: int, Ub: int, run) -> None:
        """Once per shape, before the first call at it: ``run`` launches what a rerun needs, the input graph at full length,
        one exact layer (all layers share its graph) and the output graph. So they are compiled and loaded now, and not at the
        first overflow, where a request would wait for them."""
        if (Nb, Ub) in self._fallback_ok:
            return
        t0 = time.perf_counter()
        wait(run())
        self._fallback_ok.add((Nb, Ub))
        self.log(f"rank {self.rank}: fallback to the exact kernel ready at {Nb} x {Ub + Nb} in {time.perf_counter() - t0:.1f} s")

    def _split_verdict(self, den: torch.Tensor) -> str:
        """``switch_layers`` for the row sums of a token-split call. All ranks see the same sums, so they take the same branch."""
        d = den.cpu()[-self.L:].to(torch.float32).nan_to_num(nan=float("inf"), posinf=float("inf"))
        self.den_seen = max(self.den_seen, float(d.max()))
        if self.tp > 1:
            dist.all_reduce(d, op=dist.ReduceOp.MAX)
        before = set(self.wide_layers)
        verdict = switch_layers(d.tolist(), self.wide_layers)
        if self.rank == 0 and (verdict != "ok" or self.wide_layers != before):
            print(f"gen attention: largest row sum {float(d.max()):.1e}; layers with a shift per query now {sorted(self.wide_layers)}; "
                  f"{dict(ok='no rerun', again='running the call again', exact='computing the call again with the exact kernel')[verdict]}; "
                  f"calls run again so far {self.reruns + (verdict != 'ok')}", flush=True)
        return verdict

    def _sampled_failed(self, den: torch.Tensor) -> bool:
        """Did any softmax row sum of this call exceed DEN_LIMIT (or is NaN) on any rank? The ranks agree on the
        answer before anyone branches: they hold different heads or queries, and must run the same collectives next."""
        d = den.cpu()
        bad = ~(d <= DEN_LIMIT)
        self.den_seen = max(self.den_seen, float(d.max()))
        flag = torch.tensor([int(bad.any())], dtype=torch.int32)
        if self.tp > 1:
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if bad.any():
            layers = (bad.nonzero()[:, 0] - len(d) + self.L).tolist()
            print(f"rank {self.rank}: sampled gen attention overflowed in layers {layers}; computing the call again "
                  "with the exact kernel", flush=True)
        return bool(flag.item())

    def gen(self, handle: str, x: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None,
            t_emb: torch.Tensor | None = None) -> torch.Tensor:
        """Gen tower over the gen tokens (host tensors) against the und K/V of ``handle``. -> h [N, H] (host,
        before the final norm). ``cos`` / ``sin`` None: reuse the tables of this handle's previous call.
        With ``t_emb`` [H], ``x`` is the vision rows [N, C + 1] = (patch, 1 for a noisy token) instead of hidden states:
        proj_in, the final norm and proj_out also run on the device, and the prediction rows are left in ``self.pred``.
        h is then a device tensor, on every rank: only rank 0 reads anything back, and only the prediction rows."""
        kv, U, Ub = self.und_kv[handle]
        self.und_kv.move_to_end(handle)
        N = x.shape[0]
        Nb = bucket(N, GEN_BUCKETS, GEN_ALIGN, GEN_MAX if _GEN_ATTN is None else GEN_MAX_NKI)
        nki, G = gen_plan(Nb, self.L, _GEN_ATTN is not None, *self.gen_small)
        sampled = nki and Nb > GEN_SAMPLED_MIN
        split = sampled and bool(self.split_w)
        if cos is not None:
            kmask = torch.zeros(Ub + Nb, dtype=torch.bool)
            kmask[:U] = True
            kmask[Ub:Ub + N] = True
            if nki:
                from .gen_attn_nki import MASKED

                kmask = torch.where(kmask, 0.0, MASKED).to(torch.float32)[:, None]
            cos, sin = self._pad(cos, Nb, 1.0), self._pad(sin, Nb)
            self.gen_geom[handle] = (N, cos.to(self.dev), sin.to(self.dev), kmask.to(self.dev))
            self.split_geom.pop(handle, None)
            if split:
                self.split_geom[handle] = self._split_geometry(handle, cos, sin, N)
        n0, cd, sd, md = self.gen_geom[handle]
        assert n0 == N, (n0, N)
        td = None if t_emb is None else t_emb.to(self.dev)

        def embed(x, n):  # some rows of the call's input, padded to n
            if td is None:
                return self._pad(x.to(BF16), n).to(self.dev)
            p = self._rows(x, n)
            h = self._throttle(self.in_g(p, td, *self.in_dev))
            self._check("proj_in", h, self._in_host, p, td)
            return h

        n, S = split_lengths(N, U, self.tp)
        xd = embed(x[self.rank * n:(self.rank + 1) * n], n) if split else embed(x, Nb)
        pred = None
        if G > 1:
            for g in range(0, self.L, G):
                flat = [t for i in range(g, g + G) for t in (*kv[i], *self.gen_w[i])]
                xd = self._throttle(self.gen_grp_gs[nki](xd, cd, sd, md, *flat))
        else:
            def layers(xd):
                for w, (k, v) in zip(self.gen_w, kv):
                    xd = self._throttle(self.gen_gs[nki](xd, cd, sd, k, v, md, *w))
                return xd

            if sampled:
                def fallback():
                    h = self.gen_gs[nki](embed(x, Nb) if split else xd, cd, sd, *kv[0], md, *self.gen_w[0])
                    return h if td is None else self.out_g(h, *self.out_dev)

                self._ready_fallback(Nb, Ub, fallback)
                x0, den = xd, self.den0
                if split:
                    fresh = (n, S) not in self._split_ok
                    self._split_self_test(n, S)
                    rope, own, kv_all, ms = self.split_geom[handle]
                    fp8 = self.split_w[0].sqkv is not None
                    if fp8:
                        xd = self._throttle(self.stream_in_g(xd))
                    xs = xd

                    def split_layers():
                        """All layers from ``xs``, and the output rows if asked for: queued before the row sums are read, so that the device does not wait."""
                        xd, den = xs, self.den0
                        for i, (w, (k, v)) in enumerate(zip(self.split_w, kv_all)):
                            g = self.gen_split_wide_g if i in self.wide_layers else self.gen_split_g
                            xd, den = self._throttle(g(xd, den, *rope, k, v, ms, *own, *[t for t in w if t is not None]))
                        xd = self._throttle((self.stream_out_g if fp8 else self.gather_g)(xd))
                        return xd, den, None if t_emb is None else self._throttle(self.out_g(xd, *self.out_dev))

                    if fresh and self.gen_split_wide_g is not None:  # compiled and loaded now, not at the first overflow
                        wait(self.gen_split_wide_g(xs, den, *rope, *kv_all[0], ms, *own, *[t for t in self.split_w[0] if t is not None])[0])
                    xd, den, pred = split_layers()
                else:
                    self._sampled_self_test(Nb, Ub)
                    for w, (k, v) in zip(self.gen_w, kv):
                        xd, den = self._throttle(self.gen_smp_g(xd, den, cd, sd, k, v, md, *w))
                    if t_emb is not None:  # queued before the check, so that the device does not wait for the host
                        pred = self._throttle(self.out_g(xd, *self.out_dev))
                # on "meta" (compiling ahead) there is no value to read: trace the fallback too
                if den.device.type == "meta":
                    exact = True
                elif split and self.gen_split_wide_g is not None:
                    while (verdict := self._split_verdict(den)) == "again":  # ends: every round adds a layer to ``wide_layers``
                        self.reruns += 1
                        xd, den, pred = split_layers()
                    exact = verdict == "exact"
                else:
                    exact = self._sampled_failed(den)
                if exact:
                    self.reruns += 1
                    xd, pred = layers(embed(x, Nb) if split else x0), None
            else:
                xd = layers(xd)
        if t_emb is not None:
            self.pred = self._throttle(self.out_g(xd, *self.out_dev)) if pred is None else pred
            self._check("proj_out", self.pred, self._out_host, xd)
            return xd[:N]
        return xd.cpu()[:N]

    # -------------------------------------------------------------------------------- VAE decode (opt-in)
    def vae_decode(self, z: torch.Tensor):
        """Decoder latents z [1, 48, T, h, w] (BF16, host, on every rank) -> clip in [-1, 1] on the host (rank 0; the other
        ranks return what their part of the decoder returns). Queued gen launches finish first."""
        if self.vae is None:
            from .vae import build_decoder

            self.vae = build_decoder(self.model, self.rank, self.tp)
        while self._pend:
            wait(self._pend.popleft())
        return self.vae.decode(z)

    # -------------------------------------------------------------------------------- AR (Reasoner) path
    def ar_prefill(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ctx: int) -> torch.Tensor:
        """Prompt embeddings [U, H] at positions 0..U-1 -> full-vocab logits of the last prompt token [V]."""
        U = x.shape[0]
        Ub = bucket(U, UND_BUCKETS)
        ctx = bucket(max(ctx, Ub), CTX_BUCKETS)
        if self.ar is None or self.ar["ctx"] != ctx:
            nkv = self.cfg.num_key_value_heads // self.tp
            shape = (ctx, nkv, self.cfg.head_dim)
            self.ar = {"ctx": ctx, "kv": [(torch.zeros(shape, dtype=BF16).to(self.dev),
                                            torch.zeros(shape, dtype=BF16).to(self.dev)) for _ in range(self.L)]}
        xd = self._pad(x.to(BF16), Ub).to(self.dev)
        cd, sd = self._pad(cos, Ub, 1.0).to(self.dev), self._pad(sin, Ub).to(self.dev)
        for w, (kc, vc) in zip(self.und_w, self.ar["kv"]):
            xd, k, v = self._throttle(self.und_g(xd, cd, sd, *w))
            self._throttle(self.kvw_g(kc, vc, k, v))
        row = torch.tensor([U - 1], dtype=torch.int64).to(self.dev)
        return self.head_g(xd, row, self.norm_und, self.lm).cpu()[0]

    def ar_decode(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos: int) -> torch.Tensor:
        """One token embedding [1, H] at ``pos`` -> full-vocab logits [V]."""
        assert pos < self.ar["ctx"], (pos, self.ar["ctx"])
        xd = x.to(BF16).to(self.dev)
        cd, sd = cos.to(self.dev), sin.to(self.dev)
        pd = torch.tensor([pos], dtype=torch.int64).to(self.dev)
        G = self.dec_group
        if G > 1 and self.L % G == 0:
            for g in range(0, self.L, G):
                flat = [t for i in range(g, g + G) for t in (*self.ar["kv"][i], *self.und_w[i])]
                xd = self._throttle(self.dec_grp_g(xd, cd, sd, pd, *flat))
        else:
            for w, (kc, vc) in zip(self.und_w, self.ar["kv"]):
                xd = self._throttle(self.dec_g(xd, cd, sd, pd, kc, vc, *w))
        return self.head_g(xd, self.row0, self.norm_und, self.lm).cpu()[0]
