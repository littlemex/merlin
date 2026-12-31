# Known Dead Ends & Trainium2 Lessons (`merlin/serving/cosmos3_nano`)

Found during the Cosmos3-Nano bring-up on `trn2.3xlarge` (TP=4 over 4 LNC=2 logical cores, `neuronx-cc 2.28`,
`libtorch-neuronx-lite`).

1. **Unthrottled per-layer launches overflow the NRT execution queue.** 36 layers x several graphs per call are
   queued faster than they run; NRT holds ~63 executions per core and fails with "Execution Queue Full".
   Waiting on the output from 12 launches back still overflowed; 4 back works with no measurable cost
   (`LAG` in `neuron/engine.py`).

2. **Power-of-two gen buckets above 2048 waste attention + GEMM work.** 480p x 93 frames is 9360 gen tokens;
   a 10240 bucket ran 3.03 s/call vs 2.66 s/call at 9472 (multiple of 256, `GEN_ALIGN`). Gen buckets above
   2048 are 256-aligned.

3. **One graph for all 36 decode layers is not faster than 12 per graph.** One launch per layer: 15.8 ms/token;
   12 layers per graph: 11.5 ms; all 36 in one graph: 11.7 ms (and a much longer compile). Decode is now at
   96% of the measured weight-streaming + all-reduce bound; further gains need FP8 weights or NKI streaming.

4. **The und K/V reuse saves more than the und tower costs at 93 frames (open).** Without reuse a 93-frame
   call is 3.04 s, with reuse 2.68 s: ~360 ms saved, while the und tower alone at that prompt length is ~25 ms.
   Not yet explained; do not use the difference as an estimate of und cost.

5. **Host-side pitfalls in the diffusers pipeline:**
   - The pipeline requires `transformer` to be a `diffusers.ModelMixin`; the shim subclasses it.
   - Loading with the default safety checker imports `cosmos_guardrail` (not installed); pass
     `enable_safety_checker=False` for benchmarking and run NVIDIA's guardrail in a served deployment.
   - Parity fixtures captured with `output_type="latent"`: re-run with `output_type="pil"` to save images.

6. **Environment:** `neuronx-cc` is spawned by name, so the venv's `bin/` must be on `PATH` (otherwise
   `posix_spawn` fails). `import torch._dynamo` inside a function makes `torch` a local name there
   (`UnboundLocalError`); import it at module top.

7. **NKI gen attention (`neuron/gen_attn_nki.py`):**
   - A fixed `exp` offset instead of the row maximum: on captured calls the row maxima of `q.k / sqrt(128)` reach 787
     (256p), 1072 (480p image) and 1227 (93 frames), so `exp` overflows. Random inputs do not show it.
   - `accumulate` must be set on every matmul of the kernel, transposes included (`nc_matmul(is_transpose=True)`, not
     `nc_transpose`): `neuronx-cc 2.28` stops with `NCC_ILMM003` on a mix. Leaving all of them unset compiles alone but
     not inside the layer graph.
   - Edits in module-level helpers of a kernel can silently run the old kernel: `libtorch-neuronx-lite` keys its compile
     cache on `inspect.getsource` of the entry function only. The helpers are nested in `gen_attn` for that reason.
   - Subtracting the maximum and summing the rows on VectorE: it was busy 93% of the kernel's time and bounded it.

8. **Splitting 93-frame gen calls by tokens over the ranks** (one K/V all-gather instead of two all-reduces per layer):
   37.8 ms per layer against 26.8 ms split by heads / FFN features. About 12 ms of the difference is not explained.
   It pays since the attention kernel takes one rank's queries against the keys of all (`neuron/gen_attn_own_nki.py`,
   `gen_split_body`, 93-frame calls), with the MLP in its own kernel (`neuron/mlp_nki.py`). Compiler matmuls alone took
   back most of the gain: o_proj + norm + MLP on 2368 tokens with four weight shards ran in 8.0 ms, against about 6.8 ms
   for 9472 tokens with one shard.

9. **Per-token activation scales in an FP8 gen MLP gain nothing.** Host, one real 93-frame call, mean relative error of the MLP's
   output over the 36 layers: NVIDIA's recipe (one scale per tensor) 0.0458, one weight scale per output channel 0.0452, per-token
   activation scales on top 0.0452. `neuron/mlp_fp8_nki.py` therefore has one activation scale per layer.

10. **Giving up V's weakest direction per KV head to carry the attention row sums** (one matmul less per key tile): chosen from the weights,
   it costs 1.8% / 2.5% / 15.4% of the attention output in layers 0 / 6 / 12 of a 93-frame call; chosen from the call's own V still 4.7% in
   layer 12. `neuron/gen_attn_own2_nki.py` gets the row sums exactly: the softmax weights are stationary, V and a column of ones move.

11. **One softmax shift per block of 512 queries for every layer** (`neuron/gen_attn_own3_nki.py`). FP32 on the host, one real 93-frame call: a row
   sum needs at most 60 exponent units above the block's lowest maximum in 33 of the 35 layers looked at (0 to 34), but 205 in layer 30 and 1167 in layer 32; the
   alarm is at 134. Shifts per 256, 128 or 64 queries do not help there (205 / 205 / 192 and 1167 / 1167 / 1161). So the engine gives a layer that
   overflows the kernel with a shift per query (`engine.switch_layers`).

12. **Saving memory traffic in the long gen calls.** On a busy chip the power budget sets the time, so energy per call counts (driver's power reading times time per
   launch). Loops of single matmuls: all-zero operands take 60% less energy than real ones, so most of it goes with the values that move. HBM reads are 5 to 7% of the
   FP8 MLP's energy and about 0.2% of the attention's; loading the stationary operand is about 1%. One weight load per 1024 tokens instead of 512 saves
   2.2 to 2.5% of the MLP (`neuron/mlp_fp8_nki.py` does it). Sharing one K or V register load between two query blocks saves about 1% of the attention: not done.

13. **The conditional and the unconditional call in one launch.** The kernels read the weights once per pass of tokens, not once per launch: the FP8 MLP takes
   the same energy per token at 2340 and at 4680 tokens. Estimated from that, not built.

14. **Ordering the tokens so that neighbours are alike** (fewer bit flips in the moving operands): in layer 0, the only one looked at, it changes the flips
   by 0.2% or less, except in the softmax weights (2.3% at best).

15. **Host work of one clip beside the denoising of the next.** Settled 480p x 93-frame clips took 35.3 s with it and 35.0 s without (one series): under an averaged power
   budget the chip makes up for its pauses.
