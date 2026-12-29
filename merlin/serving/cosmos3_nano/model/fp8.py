"""FP8 weights of ``nvidia/Cosmos3-Nano-FP8`` for one pathway (text decode of the und tower).

The checkpoint stores every q / k / v / o / gate / up / down weight as E4M3 "fn" bytes with ONE scale per tensor
(``<module>.weight_scale``), W = w * s. The scale therefore leaves the matmul, x @ (w s) = (x @ w) s: the graph casts the
FP8 weight to BF16 (exact) next to the matmul and scales the product, so no scaled copy of a weight exists anywhere.

Trainium's e4m3 is IEEE-style (max 240, exponent 15 = inf / nan), the checkpoint's reaches 448. Weights are re-encoded as
w / 2 with scale 2 s (as qwen3_8_flash_next's ops/fp8.py does): exact except for odd subnormal results, which round by at
most 2^-10. The checkpoint's activation quantizers (``input_scale``) are not applied: activations stay BF16.
"""

from __future__ import annotations

import torch

from . import core as C
from .config import Cosmos3Config
from .weights import COL, ROW, Source, _shard

FP8 = torch.float8_e4m3fn
QUANT = ("wq", "wk", "wv", "wo", "wg", "wu", "wd")  # order of the per-layer scale vector


def halve(w: torch.Tensor) -> torch.Tensor:
    return (w.to(torch.float32) * 0.5).to(FP8)


def load_path_fp8(src: Source, cfg: Cosmos3Config, layer: int, names: dict, tp: int = 1, rank: int = 0):
    """-> (PathW with FP8 projections [in, out] in Trainium's range and BF16 norms, scales [7] FP32)."""
    out, scales = {}, []
    for f, k in names.items():
        key = f"layers.{layer}.{k}.weight"
        if f not in QUANT:
            out[f] = src.get(key).to(C.BF16).contiguous()
            continue
        a, b = _shard(cfg, f, tp, rank)
        t = src.get_slice(key, 0 if f in COL else 1, a, b)
        assert t.dtype == FP8 and f in COL + ROW, (key, t.dtype)
        out[f] = halve(t).t().contiguous()
    for f in QUANT:
        s = src.get(f"layers.{layer}.{names[f]}.weight_scale").to(torch.float32)
        assert s.numel() == 1, (f, tuple(s.shape))
        scales.append(2.0 * s.reshape(()))
    return C.PathW(**out), torch.stack(scales)


def _mm(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """x @ (w s): FP8 weight cast exactly, the FP32-scaled product rounded once."""
    return ((x @ w.to(x.dtype)).to(torch.float32) * s).to(x.dtype)


def dec_layer(x, cos, sin, pos, k_cache, v_cache, w: C.PathW, s: torch.Tensor, hd: int, eps: float, ar=None):
    """``engine.dec_body`` with FP8 projections: one token at ``pos`` ([1]), K/V written into the caches in place."""
    n = x.shape[0]
    h = C.rmsnorm(x, w.ln1, eps)
    q = C.apply_rope(C.rmsnorm(_mm(h, w.wq, s[0]).view(n, -1, hd), w.qn, eps), cos, sin)
    k = C.apply_rope(C.rmsnorm(_mm(h, w.wk, s[1]).view(n, -1, hd), w.kn, eps), cos, sin)
    k_cache.index_copy_(0, pos, k)
    v_cache.index_copy_(0, pos, _mm(h, w.wv, s[2]).view(n, -1, hd))
    mask = (torch.arange(k_cache.shape[0], device=x.device) <= pos)[None, :]
    o = C.attend(q, k_cache, v_cache, mask)
    x = x + C._ar(_mm(o, w.wo, s[3]), ar)
    h = C.rmsnorm(x, w.ln2, eps)
    m = torch.nn.functional.silu(_mm(h, w.wg, s[4])) * _mm(h, w.wu, s[5])
    return x + C._ar(_mm(m, w.wd, s[6]), ar)
