"""FP8 linear layers of the long gen calls: loading, activation scales, and the kernels' numerics on the host.

``nvidia/Cosmos3-Nano-FP8`` stores every q / k / v / o / gate / up / down weight as E4M3 "fn" bytes with one scale per tensor,
W = w * ``<module>.weight_scale``, and the calibrated scale of the layer's input, ``<module>.input_scale`` (maximum / 448). Its norms, softmax
and attention matmuls are not quantized. Trainium's e4m3 is IEEE-style: 240 is its largest value and exponent 15 means inf or nan, so
weights are re-encoded as w / 2 with the scale 2 s (exact except for odd subnormal results, which round by at most 2^-10).

TensorE's double_row mode contracts 256 rows per instruction only if BOTH operands are FP8. One accumulation has no scale in between, so it
needs one weight scale per output channel and one activation scale per token (or coarser). ``quant_rows`` is the exact host form of the kernels' per-token
scale (qwen3_8_flash_next/neuron/ops/fp8_dynamic.py and moe_fp8x8_nki.py, copied: packages do not import each other); ``per_channel`` quantizes BF16 weights
with one scale per output channel, finer than the checkpoint's.
"""

from __future__ import annotations

import torch

from . import core as C
from .config import Cosmos3Config
from .weights import COL, ROW, Source, _shard

FP8 = torch.float8_e4m3fn
QUANT = ("wq", "wk", "wv", "wo", "wg", "wu", "wd")
FP8_MAX = 240.0  # Trainium e4m3's largest finite value
INV_MAX = torch.tensor(1.0 / FP8_MAX, dtype=torch.float32)


def halve(w: torch.Tensor) -> torch.Tensor:
    return (w.to(torch.float32) * 0.5).to(FP8)


def q8(t: torch.Tensor) -> torch.Tensor:
    """FP32 -> E4M3 (round to nearest even) -> FP32."""
    return t.float().to(FP8).float()


def pow2_ceil(v: torch.Tensor) -> torch.Tensor:
    """2^ceil(log2 v) for FP32 v >= 0 from the bits, as the kernels compute it; 0 and subnormal v give 0."""
    vf = v.float().contiguous()
    f = (vf.view(torch.int32) & -0x00800000).view(torch.float32)
    return f * (1.0 + (vf > f).float())


def pow2_recip(s: torch.Tensor) -> torch.Tensor:
    """1 / s for a power of two s; 0 gives 2^127, which only ever multiplies zeros."""
    return ((254 - (s.float().contiguous().view(torch.int32) >> 23)) << 23).view(torch.float32)


def quant_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [n, K] -> (E4M3 values of x / A in FP32, A [n, 1]), one power-of-two scale per token: never saturates."""
    xf = x.float()
    a = pow2_ceil(xf.abs().amax(-1, keepdim=True) * INV_MAX)
    return q8(xf * pow2_recip(a)), a


def per_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Weights [in, out] -> (E4M3 values up to 240 as FP8, scales [out] FP32), W ~ q * scale."""
    s = w.float().abs().amax(0).clamp_min(1e-30) / FP8_MAX
    return (w.float() / s).to(FP8), s


def load_path_fp8(src: Source, cfg: Cosmos3Config, layer: int, names: dict, tp: int = 1, rank: int = 0):
    """``src``: the FP8 checkpoint's transformer. -> (PathW with FP8 projections [in, out] in Trainium's range and BF16 norms, weight scales
    {field: float} for those bytes, input scales {field: float} as in the checkpoint, for values up to 448)."""
    out, sw, si = {}, {}, {}
    for f, k in names.items():
        key = f"layers.{layer}.{k}"
        if f not in QUANT:
            out[f] = src.get(key + ".weight").to(C.BF16).contiguous()
            continue
        a, b = _shard(cfg, f, tp, rank)
        t = src.get_slice(key + ".weight", 0 if f in COL else 1, a, b)
        assert t.dtype == FP8 and f in COL + ROW, (key, t.dtype)
        out[f] = halve(t).t().contiguous()
        sw[f] = 2.0 * float(src.get(key + ".weight_scale"))
        si[f] = float(src.get(key + ".input_scale"))
    return C.PathW(**out), sw, si


def matmul_x8(x: torch.Tensor, q: torch.Tensor, s) -> torch.Tensor:
    """x [n, in] @ (q * s) with per-token FP8 activations, FP32 elsewhere: the reference for a double_row kernel. q [in, out] FP8 values, s a number or [out]."""
    xq, a = quant_rows(x)
    return (xq @ q.float()) * a * s
