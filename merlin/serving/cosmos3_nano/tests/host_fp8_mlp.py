"""Host accuracy of FP8 choices for the gen MLP on real inputs (not a pytest file; no device).
python host_fp8_mlp.py MODEL MODEL_FP8 FIXTURE.pt     One FP32 call; per layer the relative error of the MLP's output on every 16th token."""
import sys, time
import torch
from merlin.serving.cosmos3_nano.model import core as C, fp8 as Q
from merlin.serving.cosmos3_nano.model.reference import Cosmos3Omni
from merlin.serving.cosmos3_nano.model.weights import GEN, Source
from merlin.serving.cosmos3_nano.neuron.mlp_fp8_nki import host_mlp, quantize

m = Cosmos3Omni.from_pretrained(sys.argv[1], dtype=torch.float32)
src, silu, t0 = Source(sys.argv[2]), torch.nn.functional.silu, time.time()
rel = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731


def variants(i, x, w):
    k = lambda f: f"layers.{i}.{GEN[f]}"  # noqa: E731
    si = {f: float(src.get(k(f) + ".input_scale")) for f in ("wg", "wd")}
    ck = {f: (src.get(k(f) + ".weight").float() * float(src.get(k(f) + ".weight_scale"))).t() for f in ("wg", "wu", "wd")}
    pc = {f: (lambda q: q[0].float() * q[1])(Q.per_channel(getattr(w, f))) for f in ("wg", "wu", "wd")}
    h = C.rmsnorm(x, w.ln2, 1e-6)
    act = lambda h, W: silu(h @ W["wg"]) * (h @ W["wu"])  # noqa: E731
    ref = {f: getattr(w, f) for f in ("wg", "wu", "wd")}
    full = act(h, ref)
    want = full @ w.wd
    st = lambda t, s: Q.q8((t / s).clamp(-448, 448)) * s  # noqa: E731
    tok = lambda t: (lambda q: q[0] * q[1])(Q.quant_rows(t))  # noqa: E731
    out = {"recipe": st(act(st(h, si["wg"]), ck), si["wd"]) @ ck["wd"], "static, channel weights": st(act(st(h, si["wg"]), pc), si["wd"]) @ pc["wd"],
           "token, recipe weights": tok(act(tok(h), ck)) @ ck["wd"], "token, channel weights": tok(act(tok(h), pc)) @ pc["wd"]}
    for head in (1, 4, 16):
        out[f"kernel, headroom {head}"] = host_mlp(x, *quantize(w.ln2, w.wg, w.wu, w.wd, si["wd"] * head / 4))
    r = {n: round(rel(y, want), 4) for n, y in out.items()}
    print(i, f"{time.time() - t0:.0f}s", r, "max |h|, cal", round(float(h.abs().max()), 2), round(448 * si["wg"], 2), "max |a|, rms, cal", round(float(full.abs().max()), 2),
          round(float(full.pow(2).mean().sqrt()), 4), round(448 * si["wd"], 2), "ln2 max / rms", round(float(w.ln2.abs().max() / w.ln2.pow(2).mean().sqrt()), 2), flush=True)
    return r


def gen(x, cos, sin, kv, key_mask=None):
    rs = []
    for i, (w, (uk, uv)) in enumerate(zip(m.backbone.gen_w, kv)):
        q, k, v = C.project_qkv(x, w, cos, sin, m.cfg.head_dim, 1e-6)
        o = C.attend(q, torch.cat([uk, k]), torch.cat([uv, v]), None if key_mask is None else key_mask[None], 1024)
        x = x + o @ w.wo
        rs.append(variants(i, x[::16], w))
        x = x + C.mlp(C.rmsnorm(x, w.ln2, 1e-6), w)
    print("MEAN", {n: round(sum(r[n] for r in rs) / len(rs), 4) for n in rs[0]}, flush=True)
    raise SystemExit(0)


m.backbone.gen = gen
with torch.no_grad():
    m(**torch.load(sys.argv[3], weights_only=False)["calls"][0][0])
