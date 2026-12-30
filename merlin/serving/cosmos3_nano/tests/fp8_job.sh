#!/bin/bash
# Graphs of this tree into the cache, then its two 93-frame calls on the device as the benchmark runs them (ten timed calls in a row each, memory reserve held after them), and
# their distance from FP32.   fp8_job.sh OUTDIR        Not collected by pytest.
set -eo pipefail
tree=$(cd "$(dirname "$0")/../../../.." && pwd); out=$1; mkdir -p "$out"; cd "$(mktemp -d)"
export PATH=/work/venv/bin:$PATH AB_NEFF_CACHE=/cache/neff COSMOS3_GEN_FP8=/work/model-fp8 COSMOS3_GEN_ATTN_NKI=1 COSMOS3_GEN_AR_BF16=1 PYTHONDONTWRITEBYTECODE=1
bash /work/in/prep-gen-cache.sh "$tree"
export PYTHONPATH=$tree TORCH_NEURONX_NEFF_CACHE_DIR=$AB_NEFF_CACHE NEURON_LIBTORCH_CACHE_ROOT=$(mktemp -d /work/tmp/fp8job-XXXX) NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 AB_RESERVE_MB=3500
flock /work/tmp/device.lock timeout 600 python /work/eval/bench.py --model /work/model --fixtures /work/fx --names t2v480_93 --reps 10 --out "$out/r.json" --outs "$out" | { grep -v INFO || true; }
python - "$out" <<'P'
import json, sys, torch
d = sys.argv[1]; load = lambda p: torch.load(p, weights_only=False)
for r in json.load(open(d + "/r.json")): print(r)
print("ranks agree", len({open(f"{d}/r.json.rank{k}").read() for k in range(4)} - {None}) , "(rank 0 may return host tensors)")
gold, sim = load("/work/fx/t2v480_93_fp32.pt"), load("/work/fx/t2v480_93_fp8sim.pt")
for i, g in enumerate(gold): print("call", i, "relative error", *(round(float((y.float() - g).norm() / g.norm()), 5) for y in (load(f"{d}/t2v480_93-{i}.pt"), sim[i])), "(this tree, NVIDIA's recipe)")
P
