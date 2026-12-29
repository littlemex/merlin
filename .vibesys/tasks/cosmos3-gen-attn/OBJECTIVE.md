# NKI flash attention for the Cosmos3-Nano gen pathway (uw-syfi/merlin#44)

Make the gen layer faster by keeping the attention scores out of HBM. Today `model/core.py: attend` materializes an
FP32 score tensor [8, 1024, ~9.5k] per query chunk and reads it back through softmax.

The seed is `neuron/gen_attn_nki.py` (`COSMOS3_GEN_ATTN_NKI=1`, already on for your side), two passes over the keys:
S = K Q^T in PSUM for the row maxima, then S again, E = exp(S - max) in BF16 SBUF, V^T E accumulated in PSUM, row sums
beside it. Per rank 8 query heads, 2 KV heads
(GQA groups of 4), head_dim 128; keys carry a padding mask with two invalid ranges, given as a per-key bias.

## Leads (hypotheses, not measured)

- TensorE bounds the seed: about 3 x 512 cycles per 128 keys x 512 queries x head. The four query heads of a group
  share K and V, so one weight load can serve four matmuls.
- One pass instead of two: a running maximum with rescaling, or a cheap bound of the maximum.
- Overlap: K Q^T of tile j+1 ahead of V^T E of tile j; a second accumulator bank across query blocks.
- The transposes and concatenations in `gen_layer_nki` around the kernel (q^T, k^T, o^T, the [und ; gen] cat) are extra
  HBM traffic: the kernel can produce or consume those layouts itself.
- Small calls (256p, 480p images) are launch and all-reduce bound: neither may end up more
  than 2% slower than the reference; choosing the old path below a token count is allowed.
- Known trap (measured on the captured calls): row maxima of q.k / sqrt(128) reach 787 at 256p, 1072 at 480p and 1227 at 93 frames, and go
  down to -1.5. A fixed exp offset overflows. Random test inputs do not show it.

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

## Evaluation

The check runs six real calls (text-to-image 256p and 480p, text-to-video 480p x 93 frames; conditional and
unconditional) through all 36 layers on the device. The reference tree is this task's starting commit with
no environment flag set. It passes when each call's relative L2 error (final prediction) against the FP32 CPU
reference is at most 1.10 x that of the reference tree, the output of every timed call (each has its own input) agrees
with the reference tree's within 2.5 x that error, and all four ranks return bit-identical hidden states. The
benchmark reports `time_ratio`: the geometric mean over the six calls of candidate time over reference time, two
alternating rounds of six timed calls each, after an untimed pass that compiles; prompt K/V cached. Per-call numbers, the errors and `bitwise_equal` are in the job's output.

The first run of a new graph compiles for minutes. Only one job can hold the device: run every device command with a
timeout, and kill the whole process group on a hang. An isolated kernel timing is a hypothesis; only the full
36-layer comparison decides (a fused attention + MLP kernel for this model was correct and 13% slower in the full
graph; a fused MLP kernel lost 25 to 31%).

A measured "no gain available, and why" is a valid outcome: record what you ruled out.
