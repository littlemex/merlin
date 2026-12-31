"""Without the device: perf-sim or BIRSim of the attention kernels. Not a pytest file.

    python -m merlin.serving.cosmos3_nano.tests.kc_attn_own {own | own2 | own3 | sampled} n_generated_tokens n_prompt_keys [sim]
"""

import os
import subprocess
import sys
import tempfile
import time
from dataclasses import replace

import ml_dtypes
import numpy as np
import torch
from nki.compiler.driver import _compile_bir_to_neff
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir

from ..model import core as C
from ..neuron import gen_attn_own2_nki, gen_attn_own3_nki, gen_attn_own_nki, gen_attn_sampled_nki

which, N, ub, sim = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), len(sys.argv) > 4
own = which != "sampled"
G = dict(own=gen_attn_own_nki, own2=gen_attn_own2_nki, own3=gen_attn_own3_nki, sampled=gen_attn_sampled_nki)[which]
nq, nkv, n, M = (32, 8, N // 4, N + ub) if own else (8, 2, N, N + ub)
g = torch.Generator().manual_seed(0)
q, k, v = (torch.randn(a, b, 128, generator=g).bfloat16() for a, b in ((n, nq), (M, nkv), (M, nkv)))
q[: n // 2] *= 30
keep = torch.arange(M) < M - 100
real = torch.arange(n) < n - 100
k[~keep], v[~keep] = 7, 100
np16 = lambda t: t.contiguous().float().numpy().astype(ml_dtypes.bfloat16)  # noqa: E731
ang = torch.arange(n)[:, None] * C.rope_inv_freq(128, 1e4)
cos, sin = (t.repeat(1, 2).bfloat16() for t in (ang.cos(), ang.sin()))
qn = (20 * (0.5 + (torch.arange(128) * 7 % 128) / 128)).bfloat16()
if sim:  # one real query of head 5 (KV head 1) and one padded query overflow
    top = -(-ub // 128) * 128 + 5  # a key that is not in the sample
    for i in (n // 2, n - 1):  # the raw query whose rotation is 40 x that key
        q[i, 5] = 40 * k[top, 1] if not own else C.apply_rope(40 * k[top, 1][None, None].float(), cos[i:i + 1].float(), -sin[i:i + 1].float())[0, 0] / qn.float()
mask = lambda m: torch.where(m, 0.0, G.MASKED).float()[:, None].numpy()  # noqa: E731
ins = dict(qT=np16(q.permute(1, 2, 0).reshape(nq * 128, n)), kT=np16(k.permute(1, 2, 0).reshape(nkv * 128, M)),
           v=np16(v.reshape(M, nkv * 128)), kbias=mask(keep), **(dict(qbias=mask(real), cosT=np16(cos.t()), sinT=np16(sin.t()), qn=np16(qn)) if own else {}))
art, t = tempfile.mkdtemp(), time.time()
os.chdir(art)
kk = CompileKernel(func=G.gen_attn, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=sim)
o0 = kk._compile_opts()
opts = replace(o0, neuronx_cc_backend_opts=list(o0.neuronx_cc_backend_opts) + ([] if sim else ["--enable-perf-sim=true"]),
               artifacts_dir=art, output_path=art + "/k.neff")
nir = compile_kernel_to_nir(kk, inputs=ins, compile_opts=opts, frontend=kk._frontend_cls(enable_backend_opt=False), enable_cache=False)
print("TRACED", which, n, M, f"{time.time() - t:.0f}s", flush=True)
c = _compile_bir_to_neff(nir, opts, ins)
print("COMPILED", which, n, M, f"{time.time() - t:.0f}s", flush=True)
if not sim:
    out = subprocess.run([sys.executable, "/work/eval/perfsum.py", art], capture_output=True, text=True)
    print("PERFSIM", which, n, M, out.stdout, out.stderr[-500:])
else:
    raw = np.ascontiguousarray(np.asarray(c.birsim_outputs[0])).tobytes()
    o = torch.from_numpy(np.frombuffer(raw, dtype=np.int16).copy()).view(torch.bfloat16).float()
    o = o.view(nq * 128, n).t()
    den = torch.from_numpy(np.asarray(c.birsim_outputs[1]).copy()).float()
    qr = C.apply_rope(C.rmsnorm(q.float(), qn.float(), 1e-6), cos.float(), sin.float()) if own else q.float()
    ref = C.attend(qr, k.float(), v.float(), keep[None]).reshape(n, -1)
    rows = real.clone()
    rows[n // 2] = False
    print("BIRSIM", which, n, M, "relative error", float((o - ref)[rows].norm() / ref[rows].norm()), "of the last 164 real",
          float((o - ref)[n - 264:n - 100].norm() / ref[n - 264:n - 100].norm()), "den", tuple(den.shape), "above 1e30:",
          (~(den <= 1e30)).nonzero().tolist(), "expected", [[5, n // 2]] if which == "own2" else [[1, -(-n // 512) + n // 2 // 512]] if own else "-")
