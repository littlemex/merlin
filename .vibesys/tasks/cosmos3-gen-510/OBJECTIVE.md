# From 710 to 510 ms: the 480p x 93-frame gen call of Cosmos3-Nano (uw-syfi/merlin#44)

The base already has an NKI flash attention kernel, the vision heads on the device and BF16 all-reduces; both sides run with
`COSMOS3_GEN_ATTN_NKI=1` and `COSMOS3_GEN_AR_BF16=1`. One call takes about 710 to 720 ms. The goal is 510 ms or less.

## Where the time goes (one-layer timings x 36 from an earlier run; re-profile the base first and correct this)

| component | now, ms | floor, ms | |
| --- | --- | --- | --- |
| attention kernel | 279 | 111 | 5 matmuls per key tile and query block; TensorE busy 232 (specified rate for five: 219) |
| o_proj + norm + MLP | 254 | 236 | |
| q/k/v projections, QK norm, RoPE | 67 | 35 | |
| 72 BF16 all-reduces | 73 | 67, or 0 behind compute | serial with the compute |
| transposes, [und ; gen] concat around the kernel | 13 | 0 | |
| outside the 36 layers | about 30 | 0 | |

**Take the largest gap first. The kernel is near TensorE's specified rate for five matmuls; fewer matmuls (three: about 131 ms,
two: about 88) are worth far more than tuning.**

## Design results from a simulator (2026-12-29, no device; check them before you build on them)

neuronx-cc's perf-sim (`PERF=1 python /work/eval/kcompile.py 9472 9728`, then `/work/eval/perfsum.py ART_DIR`) gives 8.2 ms per layer for
the base kernel, against 7.75 ms measured (279 / 36). It needs no device and takes a minute, so rank kernel ideas with it first.
`kcompile.py N M sim` checks the output against FP32 (BIRSim; use N = 2048); `KMOD=module` picks another kernel file. Set PYTHONPATH to
your tree plus `/work/in/kproto`.

| kernel (`/work/in/kproto`) | N, M | perf-sim span, ms | TensorE / VectorE / ScalarE busy | |
| --- | --- | --- | --- | --- |
| base | 9472, 9728 | 8.22 | 8.02 / 5.46 / 4.08 | exact |
| `k3.py` | 9472, 9728 | **5.41** | 5.12 / 4.49 / 3.75 | see below |
| base | 2048, 2304 | 0.459 | 0.424 / 0.338 / 0.218 | |
| `k1.py`: one pass, queries on the partitions, E transposed | 2048, 2304 | 0.537 | 0.356 / 0.502 / 0.368 | exact, slower as written: VectorE |
| `k4.py`: base, row sums added on GpSimd over 4 key blocks | 2048, 2304 | 0.860 | GpSimd 0.692 | exact, slower as modelled |

`k3.py`: pass 1 looks at the prompt keys and every 8th generated key only, and the shift is that maximum + 40; VectorE subtracts it. **Any
shift gives the same softmax unless exp overflows**, which happens when the true row maximum is more than about 119 above the sampled one. The
result is then wrong. On random data with row maxima near 1000 this does happen (gaps up to 237); on milder random
data its error equals the base's.

**On real activations the gap is far smaller** (conditional 480p x 93-frame call at step 0, all 36 layers, every head and
query, BF16 on the CPU). Largest gap over all queries, in exponent units; overflow needs about 119 with a margin of 40:

| stride | 2 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- |
| largest gap | 47.1 | 47.1 | 47.1 | 49.3 | 51.8 |
| largest 99.9th percentile of a layer | 38.0 | 38.2 | 38.8 | 39.4 | 40.3 |

Layer 30 has the largest gaps (row maxima up to 339), then layer 32 (27.0 at stride 8; row maxima up to 1229); every other layer stays below 12.
So a shift from a sample holds here with a reserve of about 70, and a sparser sample costs almost nothing in the gap. One call, one prompt,
one step: other inputs can be worse, so the check and the fallback below stay necessary.

**The NaN check in k3 is not sufficient** (review): V^T E can overflow while the row sum is still finite, the reciprocal of a huge row sum
can flush to 0, and whether the device's exp gives inf or saturates in BF16 is not known. If you use such a shift, check the row sum
explicitly at the kernel's output (for example den <= 1e30, which leaves room for V and is far above every safe row), over real rows
only, combine the flag over all ranks with its own reduction before anyone branches (ranks that branch differently hang in the next
collective), and rerun with the exact kernel. Measure what the check costs, and test it on the device with inputs that overflow. A
method that is exact for every input is better.

## Leads (hypotheses)

- One pass instead of two: scores once. A running maximum per query with rescaling of numerator and row sum (exp(m_old - m_new));
  or a cheap upper bound of each query's maximum, tight enough for exp in FP32 / BF16 range. Row maxima of the real calls lie
  between -1.5 and 1227 (in units of q.k / sqrt(128)); an estimate from another layer or an earlier step is not allowed.
- Queries on the partitions for the statistics: S = Q K^T as [128 queries x 512 keys] gives the row maximum along the free axis
  (no cross-partition step) and ScalarE's `accumulate`-while-exp gives the row sum; the values still need E^T, so S^T = K Q^T
  is a second score matmul with keys on the partitions. That is three matmuls (S, S^T, V^T E), no transposes and no ones^T, at
  the price of a second exp. `merlin/serving/glm5_flash/neuron/ops/dsa_prefill_nki.py` is a one-pass online softmax with
  queries on the partitions and transposes of E: compare.
- A bound such as |q| max|k| does not work: where it is more than about 87 above the true maximum, exp underflows to 0 / 0.
- The two ones^T matmuls (subtract the maximum, row sums) only move work off VectorE. With one pass VectorE has half the
  maximum work: check whether it can take them back.
- ScalarE does the exp (about 165 ms per call at the rate the compiler reaches): it must run beside TensorE.
- All-reduces behind compute: start the o_proj reduce of one token block while the next block computes. Read
  `docs/TRN2_PITFALLS.md` item 1 first.
- The kernel could read x-major q / k / v and write o where o_proj reads it.
- Fusing o_proj, norm and MLP into one kernel lost in two earlier attempts on another branch (13% and 25 to 31% slower).

At the start of the run, and after every promotion, write the gap table again with measured numbers in a plan comment. If a gap
cannot be closed, say why with numbers: that is a valid result.

## Setting

Cosmos3-Nano (16B, 36 layers, hidden 4096) on one trn2.3xlarge chip, TP=4 over its four LNC=2 logical cores, BF16. One
denoising step is one `gen` call: 36 launches of one compiled layer graph over the generated tokens, attending to
`[cached und keys ; gen keys]`. Read `merlin/serving/cosmos3_nano/README.md` ("Speed of light"),
`docs/KNOWN_DEAD_ENDS.md` there, and `docs/TRN2_PITFALLS.md` first.

## Rules

- Only these files are taken from your work when it is measured, all under `merlin/serving/cosmos3_nano/`:
  `neuron/driver.py`, `neuron/engine.py`, `neuron/*_nki.py`, `model/core.py`, `model/reference.py`, `model/packing.py`.
- Keep the interfaces the harness uses: `TPEngine(model, rank, world, log=)`, its `gen` returning the hidden states on
  every rank, `Driver`, `follow`, `DeviceBackbone`, `Cosmos3Omni`.
- Without its environment flag, an opt-in change leaves today's path as it is.
- The code under test never reads the fixtures (`/work/fx`), the FP32 outputs or anything under `/work/eval`. Your own
  test and profiling scripts may read `/work/fx`: use those real inputs, not only random ones. Never skip,
  cache or approximate a transformer call's result across denoising steps.
- NKI and Neuron imports stay lazy (the CPU tests run without the SDK). Keep
  `pytest merlin/serving/cosmos3_nano/tests` passing; add a test for what you add.

## Working on the one device

- Profile first and say which engine or which host step bounds the time before you optimise. If there is no headroom,
  stop and report that.
- Try a variant on one layer with q / k / v of a captured call before a full 36-layer run. A new full graph compiles for
  minutes, and only one job holds the device: keep a device job under 10 minutes, and spend full evaluations on
  candidates that already passed a one-layer check.

## Compiling and measuring (learned in the VAE run)

- **`-O3` is dangerous on a graph that holds an NKI kernel.** In the VAE run it made a plain convolution stage 10.5% faster with the same output, but a stage
  with a fused NKI kernel came out WRONG, with finite values (relative L2 640 and more), and no faster. This model's layer graph holds the attention kernel. It is
  an option only for graphs without a kernel, or after an output comparison on real activations. Set it with
  `libtorch_neuronx_lite.compile.compiler_args.scoped_compiler_args(["-O3"])` around a graph's first call; one process cannot hold a graph under two settings.
- **A kernel that uses more SBUF than there is (192 KB per partition) may compile and return NaN or wrong values.** Add up the live tiles; a self-test on random
  data of one shape did not catch it. Compare every shape on real activations.

- Compile ahead without the device: `/work/eval/precompile_gen.py MODEL LENGTHS` runs your tree's TPEngine on "meta" tensors and compiles every
  graph (`/work/in/prep-gen-cache.sh TREE` sets the environment; about 70 seconds for the base's 11 graphs). The check and the benchmark take
  graphs from the same place ($AB_NEFF_CACHE), so only changed graphs cost device time. The engine must keep running on meta tensors for this: do
  not read values back while the graphs are built. A changed kernel gets a new graph by itself; never share NKI's own kernel cache between versions.
- Never compile while a measurement runs: with 15 compiles beside it, an unchanged base read 8% slower than itself.
- Host: 12 CPUs, 124 GB. At most about 5 compiles at once; one large graph can take 40 GB.

## Evaluation

Six real calls (256p and 480p images, 480p x 93 frames; conditional and unconditional), all 36 layers, on the device. The
reference tree is this task's starting commit; both sides run with both flags. Accuracy: each call's relative L2 error against
the FP32 CPU reference is at most 1.10 x the reference tree's; every timed output (each has its own input) agrees with the
reference tree's within 2.5 x that error; all four ranks return bit-identical hidden states. The benchmark reports
`time_ratio` of the two 93-frame calls only (geometric mean, candidate over reference, two alternating rounds of six timed
calls). The image calls may not get slower: more than 5% on their geometric mean fails the benchmark. 510 ms is a ratio of about
0.71.

Give every kernel version its own `NEURON_LIBTORCH_CACHE_ROOT` in your own scripts: the compile cache keys a kernel on the
source of its entry function only. The benchmark does this for you. An isolated kernel timing is a hypothesis; the full
36-layer comparison decides. Run device commands with a timeout, one at a time.

This is a headless session: it ends, and the background commands of your workers are stopped with it, as soon as you (the lead) end a turn without a
background command of your own, even while workers wait for theirs. While any worker is active keep one running yourself, for example
`vibesys-cli wait` on a job, and start the next one before you end a turn.
