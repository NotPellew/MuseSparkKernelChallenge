# Launch-flag tuning, grok (X + web), 2026-11-17

Research only. No serving run was started. Every effect below is **CLAIMED** unless the source measured it, and even those measurements are on other models, other GPUs, or newer SGLang than `297e54fd`. Nothing here is a judge number.

Judge today: `--mem-fraction-static 0.85`, `--speculative-num-draft-tokens 8`, `--speculative-draft-attention-backend fa4`, `--hicache-size 160`, `--chunked-prefill-size 16384`, `--max-running-requests 32`. Target attention is unset, so Hopper picks `fa3`. Workload: 74,160-token first turn, then +753, 220 output tokens, 13 turns, cache hit 0.92, loads 1/4/16/32. Score counts every context token. First-turn prefill is 32/52/65/67% of the wall at those loads. c32 GPU KV is 1.95 M tokens against about 2.56 M of live context. Patch is about 0.8 GB/GPU under stock; the rule is +2 GB, so about 2.8 GB of GPU headroom. `dev/research/SERVING_HEADROOM_20261113/MERGE.md` says a decode-only lever is worth at most about 2% of the score.

## Slate

Run one change at a time. Read the startup line for `available_gpu_mem`, full-pool tokens, and SWA-pool tokens before trusting a memory result. Combine only the pairs marked yes, and only after each piece has booted.

| # | Exact flags | Users | Expected direction and size (CLAIMED) | Risk | Combine |
| --- | --- | --- | --- | --- | --- |
| 1 | `--swa-full-tokens-ratio 0.2` | 32, then 16 | More of the fixed GPU pool goes to the 16 full-attention layers. c32 is the load that does not fit. A useful move is several percent of score if the log shows the SWA pool far above 32 × 2,048. Zero if Muse already sized the pools. | Medium. If the SWA pool drops below `chunked-prefill-size`, long prompts can sit unschedulable and stall the queue (GitHub issue 31205). Abort unless the log shows SWA tokens > 16,384 + page size and > 32 × 2,048. Does not by itself raise `over_stock_gb` (same total pool). | Yes with 2 and 6, after each boot. Not with a larger chunk until the SWA pool still clears the new chunk size. |
| 2 | `--speculative-draft-window-size 2048` | 32 | Draft attends 2,048 tokens. If this build still reserves full-context draft KV, capping the window frees that pool. A later PyTorch write-up, not this flag, measured 38% more target tokens from moving draft KV into the SWA pool. Here the honest expectation is "large or zero". | Medium. Flag name in `297e54fd` may still be `--speculative-dflash-draft-window-size` (docs alias through April 2026). Unknown flag aborts startup. Window must be ≥ draft-token count. If the sizer does not shrink the draft pool to match, the next step is an OOM, not a speedup. | Yes with 1 and 6. |
| 3 | `--chunked-prefill-size 24576 --max-prefill-tokens 24576` | 1, then 16. Add 32 only if 16's TTFT is under about 1.5× stock | 74,160 tokens is 5 chunks at 16,384 and 4 at 24,576. One fewer prefill forward per first turn, on the patch's fast path (regroup ≥ 8,192, row-shard ≥ 4,096, scratch cap 24,576). GLM-5.3 on 4×H200 measured 35,661 → 43,575 input tok/s when chunks went to 32K, but that step also turned on async tensor-parallel compute. CLAIMED here: a few percent of prefill, less of the geometric mean. | Medium. 32,768 would pass the 24,576-row scratch cap; do not try it in the same run. Bigger prefill graphs eat the 2.8 GB headroom and can miss the captured bucket. A longer chunk makes the other 31 users wait, so TTFT at 32 is the failure mode. Raising the chunk without `max-prefill-tokens` does nothing if 16,384 is still the admission cap. | Not with 7. With 1 only if SWA pool > 24,576. |
| 4 | `--speculative-num-draft-tokens 6` | 32 and 1 | Official Muse DFlash2 acceptance length is 3.25–5.37 on short sets, and long context is worse (secondary report 2.2–3.3 at 32K). Width 8 verifies tokens that are usually rejected. 32 users × 8 tokens is 256 verify rows, under the patch's 8,192-token MoE gate, so this is stock-sized MoE. CLAIMED: up to a couple of percent at c32, small at c1. Decode is the minority of the wall. | Medium. The checkpoint's block size is 8. Some builds reject any other width at startup; some accept it (a Qwen DFlash2 sweep ran 6/8/9/10/12). If acceptance falls below 6, the extra rounds can erase the cheaper verify. Final tokens stay exact (thresholds are not touched). | Alternative to 5, not together. Can sit with 1–2. |
| 5 | `--speculative-num-draft-tokens 12` | 1 only | LMSYS, on 8×GB300 with a megakernel, verified 16 and accepted 6.6, and said 16 beat 8 for reaching that length. A Qwen DFlash2 sweep on one Spark measured block 10 at 41–42 tok/s versus 34 at block 8 for one user, and block 8 winning once concurrency hit 8. CLAIMED: possible c1 gain, likely c32 loss. Kept off 16 and 32 so a regression there cannot dominate the geometric mean until c1 has moved. | Medium startup risk, same as 4. Wider verify costs more experts per step. | Do not combine with 4. Leave 32 alone until c1 wins. |
| 6 | `--mem-fraction-static 0.86` | 32 | Only if the current log's `available_gpu_mem` is above about 12 GB. Docs: `mem_fraction_static = (weights + KV pool) / capacity`. On a 141 GB H200, +0.01 is about +1.4 GB of KV. That is inside the 2.8 GB headroom and too small to close 1.95 M → 2.56 M by itself (a few percent more tokens). | High if the log is already near 5–8 GB free: prefill OOM, dead 90-minute run. 0.87 is about +2.8 GB and sits on the +2 GB line once the patch's 0.8 GB underage is spent. Do not lower the fraction. | After 1 and 2, not before. The ratio and the window change how the extra bytes are split. |
| 7 | `--decode-attention-backend trtllm_mha --page-size 64 --speculative-attention-mode decode` | 1, then 16 if it boots | Current SGLang docs call TRT-LLM XQA the H200 decode backend and say it "only works well for page size 64". Default speculative verify uses the prefill backend, so the mode flag is what puts verify on that kernel. No Muse H200 number exists. | High. Page 64 is legal for this backend; FP8 KV and sliding window are in the support matrix; spec top-k>1 is not, and DFlash is top-k 1. FA4 as the target backend is a bad bet: the same matrix marks FA4 FP8 KV unsupported. Page 64 drops at most one partial page of prefix match per turn (under 64 tokens on an 80k prefix). | Alone. |
| 8 | `--num-continuous-decode-steps 2` | 1 | Docs: more than one decode step per schedule "can increase throughput but may also increase TTFT". With DFlash, one step already verifies a block, so the scheduler is not the 220-token path. CLAIMED: under about 2%, and only at c1. | Low for correctness. TTFT rises if a prefill waits out the extra steps. Useless at c32, where prefill owns the wall. | With 4 or 5. Not worth a c32 slot. |
| 9 | `--hicache-write-policy write_through --hicache-io-backend direct --hicache-mem-layout page_first_direct` | 32, and only if `/cache_report` shows host hits rather than recomputes | L2 is already on at 160 GB/rank (1.28 TB host across 8 ranks). A larger `--hicache-size` does nothing while the host pool is not full, and it does not move GPU `over_stock_gb`. `write_through` is the documented policy when bandwidth can take it. `page_first_direct` is the layout the HiCache page says is compatible with FA3. | Medium. `write_back` has crashed mid-eviction under load (issue 19212, Feb 2026). Host OOM if size goes up and the box lacks the RAM. Kernel I/O plus `page_first` is the faster recipe in the same page, but that layout is not the FA3 one. Skip the whole row when the report shows device hits only: at 0.92 hit rate the miss may already be recomputed, and I/O will not fix that. | After 1. Independent of chunk size. |

Do not combine 3 with 7 on the first boot. Two new graph shapes at once make a failure undiagnosable.

## Why this order

The score pays for wall time on the 74k first turn, then punishes c32 if the live set falls out of GPU. Flag work that speeds decode, reorders the queue, or inserts decode rounds between prefill chunks fights that.

Public H200 evidence agrees. LMSYS's GLM-5.3-Flash write-up (4×H200, 64K input) got its prefill jump from larger chunks and less synchronization, and its decode jump from fitting more requests, not from a fancier schedule. The unified-radix multi-turn numbers on H200 (DeepSeek-V4-Flash, 4×H200, 48 clients, 60 rounds of 4,096+16) went 9.4K → 14.3K effective input tok/s from GPU+host, and 145.5K only after a 500 GiB L3 tier. L3 storage flags are denied. Our 0.92 hit rate means L1+L2 is already doing the job the 14.3K point describes; another 40 GB of host will not repeat the L3 cliff.

## Knob notes

### Chunk size, max-prefill, mixed chunk, schedule

`chunked-prefill-size` is the shared per-iteration compute budget, not a per-request cap. One 74k request consumes the whole budget. `max-prefill-tokens` defaults to 16,384 in current docs and is a second admission budget. The judge sets the chunk and not the max, so they match today. Move them together.

SGLang's own tuning page: shrink the chunk to 4,096 or 2,048 only to survive a prefill OOM, and expect slower long prompts. That is the wrong direction for this score. Disabling the chunk (`-1`) would prefill 74,160 tokens in one pass: activation OOM or a TTFT blowout at 32 users.

`prefill-decode-interval` (cookbook values 6, 24, 64 on Muse, other platforms) inserts decode rounds between prefill chunks. It buys inter-token latency with TTFT. The score is the prefill. Leave it unset. It is the rescue lever only if experiment 3 trips the 2× TTFT cap: try `--prefill-decode-interval 4` at users 32, and expect the score to give back some of the chunk gain.

`--enable-mixed-chunk` defaults off. Older DFlash docs forced mixed chunk and the overlap scheduler off for this algorithm. Ngram still disables both. A mixed batch also misses a prefill graph captured for a pure chunk. Not in the slate.

`--schedule-policy lpm` helps when concurrent requests share prefixes. These 13-turn chats share a prefix with themselves across turns, which the radix cache already hits under FCFS. LPM adds sort cost. Current docs also say the large-queue LPM path does not apply to hierarchical cache. `--schedule-conservativeness` (default 1): lower it only when token usage stays under 0.9 with a queue; raise it toward 1.3 only when the log says `Retract requests`. At c32 the pool is already tight, so a lower value causes retractions. Not in the slate.

`--schedule-policy shortest-prefill-first` shows up in an AMD Muse recipe. After the first wave every waiting turn is about 753 tokens, so the policy has nothing to reorder.

### mem-fraction-static and the +2 GB line

Documented formula: fraction = (weights + KV pool) / GPU capacity. The ready log's `available_gpu_mem` is what is left for activations and graphs. The tuning page wants that between 5 and 8 GB. Above that, raise the fraction 0.01 at a time until OOM. Below that, drop it.

CLAIMED arithmetic, not a measurement on this node: 141 GB × 0.01 ≈ 1.41 GB, and all of it becomes KV because the weights do not change. Stock is 0.85. The patch sits about 0.8 GB under stock, and the judge allows +2 GB, so the pool can grow about 2.8 GB before `gpu_memory.over_stock_gb` fails if that counter tracks the reserved pool. That is one step to 0.86 with margin, or 0.87 on the line. Graphs for a larger chunk, or a new attention backend, spend the same margin. Host `--hicache-size` is not in this counter.

### HiCache

`--hicache-size` is GB per rank and overrides `--hicache-ratio`. Docs require the host pool to be larger than the device pool. 160 GB × 8 = 1,280 GB host. Docs: a bigger L2 raises hit rate, and the curve is not linear. HiCache cannot pool host RAM across machines. `--hicache-storage-*` is denied.

LMSYS, September 2025, reported an 84% TTFT cut versus full recompute on cache hits, and a production code-agent trace (8 turns, >25k tokens) going from 40% to 80% hit rate and −56% TTFT. Those used an L3 backend. The H200 multi-turn table above is the number that matches "host, no storage".

X, 15 Nov 2026, `@laky_fx`: a host-eviction heap fix on MiniMax-M3.1-Flash, 4×GB300, host pool 1.6× device, 2,000 short sessions, cut mean eviction from 164 ms to 47 ms and raised throughput 34.1 → 50.8 req/s. The same post says 48 long sessions with a 96k first turn did not move (71.6 → 71.0 ms). Long sessions are our shape. That PR is newer than `297e54fd` anyway.

`--hicache-ratio` must be > 1 when size is unset. The judge sets size, so the ratio is unused.

### DFlash / DFlash2 width

Muse-Spark-Open-DFlash2 card (RadixArk): verification width 8 (1 anchor + 7 drafts), 5 layers, sliding window 2,048, selector rank 256 top-k 16. Acceptance length, per-request mean of completion tokens / verify steps:

| Set | acc_len |
| --- | --- |
| GSM8K | 5.37 |
| AIME26 | 4.19 |
| GPQA Diamond | 3.88 |
| Video-MME short | 3.74 |
| MindCube | 3.25 |

The card's own serve command uses `--speculative-num-draft-tokens 8` and `--speculative-use-block-verification`. The judge does not pass the block-verification flag. Current server-args docs define that flag for EAGLE / EAGLE3 / NEXTN, not for DFLASH. Do not add it until `297e54fd` shows it on the DFlash path. A wrong flag is a startup error.

SpecForge (16 Nov 2026): a longer block can accept more tokens per verify and still lose, because later positions accept less often. Compare acceptance with full draft-plus-verify latency. Adaptive draft length exists only for EAGLE and EAGLE3.

Other measured sweeps, none of them this model on 8×H200:

- Qwen3.8-27B DFlash2, one H200, block 8: acceptance 5.46 / 5.28 / 4.39 / 4.79 / 4.10 on GSM8K, MATH-500, HumanEval, MBPP, MT-Bench. Throughput 236.1 tok/s on GSM8K, 3.43× autoregressive (vendor blog).
- Same family, DGX Spark, `--speculative-num-draft-tokens` 6/8/9/10/12, dedicated one-user medians 26.5 / 34.08 / 35.04 / 41.2–42.0 / 29.7 tok/s. Block 10 raised acceptance from about 3.24 to about 4.82 on that fixture. Block 8 won at concurrency 8. FP8 draft weights dropped the block-10 result to 35.31. Draft quantization flags are denied.
- A Spark recipe claims verify budget 16 versus 8 was +69.3% on edit-heavy prompts and +10.5% on fresh prompts, and that 24 was past the knee. Different model, and the author says `block_size` is coerced into the verify window. Treat as CLAIMED and not portable.
- GLM-5.3-Flash, 4×H200, same verify width: DFlash2 block-8 cycle 74.14 ms versus MTP 86.94 ms (−14.7%), acceptance about 7.03 versus 7.37, output 10,570 → 11,459 tok/s (+8.4%). MoE tile tuning added another +3.1% (11,112 → 11,459). That is kernel work, not a flag, but it is the measured sign that verify-step time matters once the request fits.
- LMSYS Muse megakernel, 8×GB300, batch 1: 517 → 1,109 tok/s. They verify 16 and accept 6.6. Draft step 1.16 ms → 440 µs from fusion, not from a flag. Not our image.
- Secondary write-up of an NVIDIA Muse drafter on one GB300, vLLM, TP4/EP4, concurrency 32, 32k inputs: acceptance 3.30 greedy / 2.78 sampled, and 2.51 / 2.16 on the high-entropy slice, against about 3.7 on short MT-Bench. Long agent text accepts fewer of the 8. This is why 6 is ranked above 12 for c32.

`--speculative-accept-threshold-*` and rejection sampling are denied. Width does not change the accepted token distribution when verification stays exact.

Draft attention is already `fa4`, which the Muse cookbook pins on purpose. An April 2026 docs mirror warned that FA4 decode on Hopper lacks split-KV and loses to FA3 as context grows (about −10% at 2K, −18% at 4K, −31% at 8K, −49% at 16K, batch 1 on H100). The current attention-backend page no longer prints that table, so treat it as stale. The draft window is 2,048, so a long-sequence FA4 penalty may not apply. Do not move the draft off `fa4` in the first slate. Do not point the target at `fa4`: FP8 KV is marked unsupported, and Muse defaults to fp8_e4m3 KV (seen in our own check log).

### Attention backends on H200

Current docs, automatic selection: Hopper MHA → `fa3` when CUDA is 12.3+ and the model is supported. That matches the judge log ("Use fa3 backend by default").

The same page's H200-specific launch is `--decode-attention-backend trtllm_mha` with page size 64 (XQA). Prefill stays FA3 unless you also set the prefill backend. Hybrid mode: `--speculative-attention-mode decode` (docs say recommended) sends draft and verify through the decode backend; the default `prefill` does not. TRT-LLM MHA allows spec top-k = 1, FP8 KV, sliding window, and native page sizes 16/32/64.

`--page-size` defaults to 1. Docs: page size 1 matches every token; a larger page is faster and drops a partial last page from the prefix cache. A 753-token turn fills many 64-token pages, so the wasted tail is under one page. Worth changing only together with XQA, which requires 64.

`--enable-dp-attention` / `--dp-size`: the tuning page prefers data parallelism for throughput, via separate servers, not `--dp-size` inside one server. An 816B NVFP4 replica already needs all 8 H200s. The H200 cookbook line is Marlin, TP8, EP8, no DP attention. DFlash docs have at times said no DP attention. Not in the slate.

`--enable-two-batch-overlap` is documented as unsupported for tree speculation. DFlash is a linear block. No H200 measurement. Overlap for DFlash showed up as env vars (`SGLANG_ENABLE_SPEC_V2`, `SGLANG_ENABLE_DFLASH_SPEC_V2`) on a Qwen3-8B B200 GSM8K run: 9,688 → 12,360 tok/s at concurrency 32. That is not a launch flag, and April 2026 docs said DFlash turns the overlap scheduler off. Out of slate unless the flags file can set those variables and `297e54fd` contains the path.

### SWA ratio and unified memory

Muse Spark Open, PyTorch blog 10 Nov 2026: 62 MoE layers, 8 of 256 experts, 46 sliding-window layers (window 2,048) and 16 full layers, 128 query heads, 16 KV heads, head dim 64. The draft is 5 layers and only attends 2,048 tokens. The same post says a server that allocated draft KV for the full context was spending about a third of per-token KV on the draft, and that serving the draft from the SWA pool held 38% more tokens. That is a code change in a newer stack. Experiment 2 is the flag-shaped attempt to get the window; it may already be the default.

`--swa-full-tokens-ratio` is SWA tokens / full tokens, per layer, not weighted by the 46:16 layer split. Current docs default 0.8. Cookbook overrides on Muse: 0.1 (B300), 0.15 (several Blackwell configs), 0.2 (AMD, 128 running requests), 0.4 (an early day-0 command). A wrong static split is expensive in the other direction too: unified-memory measurements on one H200, GPT-OSS-20B, lost 12% throughput at ratio 0.1 versus that model's default (7,910 vs 9,030 tok/s). So 0.2 is the probe, not 0.02.

`--enable-unified-memory` is how current SGLang avoids this knob. The cookbook's "high throughput" Muse preset turns speculation off to enable it. The judge forces DFLASH. Startup validation may reject the pair on `297e54fd`. Not in the slate.

Issue 31205 (July 2026, DeepSeek-V4, not Muse): with ratio 0.1 the SWA pool was 20,992 tokens, `chunked-prefill-size` was 32,768, and any prompt whose chunk budget exceeded the SWA pool was deferred forever, pinning FCFS. The check is `min(prompt, chunk) + page` against the whole SWA pool. Experiment 1 has to print the pool and stop if it fails that inequality.

### num-continuous-decode-steps

Default 1. The flag runs that many decode steps before the scheduler looks at prefill again. A 4× Spark Qwen recipe sets 2 next to DFlash2, with no isolated measurement. MERGE already caps a pure decode lever near 2% of this score. Ranked 8th because it is one integer and the TTFT risk is real at 16 and 32.

### CUDA-graph prefill flags

Denied: `--cuda-graph-max-bs-decode`, `--cuda-graph-config`, `--cuda-graph-bs-decode`. Not denied: prefill graph width. The patch captures prefill buckets up to the chunk size, so experiment 3 already changes that capture. `--disable-prefill-cuda-graph` would throw the patch's captured buckets away. Do not set it.

### OKC serving track

`https://openkernelchallenge.dev/rules` (fetched 17 Nov 2026): serving runs SGLang v0.5.23, you may change launch flags except the fixed ones, GPU memory at most 2 GB/GPU over stock, one 8×H200 node, up to 90 minutes. The updates page changes the base commit and the queue priority. It does not publish a flag recipe.

X search for the challenge plus flag / hicache / DFLASH / SGLang returned kernel-track posts (Databricks, 13 Nov 2026, 2nd place, 2.5× over SGLang kernels, 300k+ submissions). No serving-flag recipe, no one reporting a `chunked-prefill-size` or `hicache-size` they used on the judge. Public kernel repos that include a `serving/RULES.md` copy the rules and do not publish a tuned command.

## Do not run

- `--chunked-prefill-size -1`, or any chunk below 8,192. Slower first turn, or one giant prefill.
- `--chunked-prefill-size 32768` until 24,576 has booted and the scratch cap is confirmed. The patch's WGS scratch is 24,576 rows.
- `--mem-fraction-static` at 0.84 or below, or at 0.88+. One shrinks the tight pool. The other crosses +2 GB.
- `--attention-backend fa4` or `--prefill-attention-backend fa4` on the target. FP8 KV is unsupported in the current matrix.
- `--enable-dp-attention`, `--dp-size`, `--nnodes`, anything in the denied list (precision, context length, draft quantization, hicache storage, max-running-requests, cuda-graph decode bs).
- `--hicache-write-policy write_back` as an experiment. It is the policy with a public eviction crash.
- `--prefill-decode-interval` as a score play. It slows the phase the metric counts.
- `--enable-unified-memory` on this image while DFLASH is mandatory.
- A wider draft (12 or 16) at users 32 before users 1 has improved.

## Sources

- SGLang hyperparameter tuning: `https://docs.sglang.io/advanced_features/hyperparameter_tuning.html`
- Server arguments (chunk, schedule, page, SWA ratio, continuous decode, mixed chunk, speculative flags): `https://docs.sglang.io/docs/advanced_features/server_arguments.md`
- Attention backends, including the H200 XQA note and the FP8/page-size matrix: `https://docs.sglang.io/advanced_features/attention_backend.html`
- HiCache best practices and design: `https://docs.sglang.io/docs/advanced_features/hicache_best_practices`, `https://docs.sglang.io/docs/advanced_features/hicache_design`
- HiCache measurements: `https://lmsys.org/blog/2025-09-10-sglang-hicache`
- Unified radix, H200 multi-turn table: `https://www.lmsys.org/blog/2026-08-11-unified-radix-cache`
- GLM-5.3-Flash on H200, chunk 32K and DFlash2 cycle times: `https://www.lmsys.org/blog/2026-11-01-glm53-h200-pd` and `https://x.com/lmsysorg/status/2119878431831978221`
- Muse cookbook (Marlin on H200, FA4 draft, ratio 0.1 / 0.15, draft width 8): `https://docs.sglang.io/cookbook/autoregressive/Meta/MuseSparkOpen`
- DFlash2 card and the width-8 serve command: `https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2`
- SpecForge DFlash2 (longer block vs acceptance): `https://sgl-project.github.io/SpecForge/concepts/DFlash2.html`
- Muse layer split and the draft-KV memory note: `https://pytorch.org/blog/optimizing-muse-spark-open-on-tpu-v7-with-sglang-torchtpu/`
- LMSYS Muse megakernel, verify 16 / accept 6.6: `https://www.lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast/` and `https://x.com/lmsysorg/status/2120566740560261237`
- Qwen DFlash2 block sweep 6–12: `https://github.com/Weschera/Qwen3.8-27B-NVFP4-DFlash2-DGX-Spark`
- SWA pool hang when the pool is smaller than the chunk: `https://github.com/sgl-project/sglang/issues/31205`
- `write_back` eviction crash: `https://github.com/sgl-project/sglang/issues/19212`
- DFlash draft-KV bytes vs layer-ratio sizing: `https://github.com/sgl-project/sglang/pull/34234`
- DFlash overlap (env, B200, not a flag): `https://github.com/sgl-project/sglang/pull/20547`
- Unified memory and the 12% ratio miss: `https://www.lmsys.org/blog/2026-11-11-unified-memory`
- Host-eviction heap, short vs 96k sessions: `https://x.com/laky_fx/status/2121837655138701786`
- Rules: `https://openkernelchallenge.dev/rules` and `https://openkernelchallenge.dev/updates`
- Pipeline-parallel chunk study (H20, 4K–6K optimal, not our topology): `https://lmsys.org/blog/2026-01-15-chunked-pipeline`
