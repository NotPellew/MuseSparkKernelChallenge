# v2f design decision: what to add after v2e (Fable 5.2, 2026-11-15, 00:43 UTC)

Answer to `BRIEF_fable.md` (md5 `8c4124eb…`). Design only: no patch, no okc job, no box, no GPU job, no git write.
- SGLang read at `297e54fd` from a fresh fetch in dev-job `20261114T235345-fable-v2f-design-5beebf62a6e5` (paths below are relative to `python/sglang/`). Upstream history after the base was fetched without blobs for the add-on audit.
- The judge image `lmsysorg/sglang@sha256:f832b5c3…` is on this PC. I ran five short import / file-list probes in it (CPU only, `--network none`, `--cpuset-cpus=6,7,14,15`); the last one is kept as evidence.
- Base of v2f: v2e, `serving/m0e_v2e_20261114/patch.diff` (md5 `eaeb7407…`). `P:n` = line n of that file.
- Evidence written beside this file, in `evidence/`:
  - `judge_image_probe.log` and `upstream_commits.log`;
  - `check_bank_algebra.py` and its `.log`: a CPU check of the decoder's index formulas against the patch's own packer (a deliberately wrong formula makes it fail);
  - `xc_probe_gemm.py` and its `.log`: a CPU-only cross-compile of a sketch of the GEMM for sm_90a with the judge's Triton version. It is a design probe, not patch source.

Labels: **MEASURED** = copied from a judge, box, image or source file (named). **DERIVED** = arithmetic on measured numbers or a fact read from source. **CLAIMED** = a model or estimate.

**News the brief did not have:** the third H200 start has finished (23:01-23:20 UTC, 20.2 GPU-min). Stage 2b PASS, stage 3 Part B PASS, but the v2e extension is INCOMPLETE: the stock stage hit its 240 s cap (exit 124) and every later stage lacked its inputs. So there is still **no measured speed or numerics of regrouping** (MEASURED, `h200/results/m0e_ops_20261114T203045Z/ATTEMPT3_REPORT.md`, `…/raw_results/50_v2e/stock/{cap,exitcode}`).

---

## 1. Decision

1. **Lever (A) is smaller than the merge assumed, and I size v2f accordingly.**
   - The merge's 5.1-6.6 ms against Marlin's 11.3-11.6 ms compares (A) with the chunk loop, on a routing where one expert holds half of the routes. v2e's regrouping already removes the re-streaming per chunk.
   - What is left for (A) is the re-decoding of an expert once per 64 routes. Decoding once instead costs a 100 MB BF16 write and read-back. At the route count uniform routing gives (512 per expert at 16,384 tokens) both designs move the same bytes: 226 MB against 230 MB per expert (DERIVED, F6). (A) wins only for experts far above that.
   - **Expected gain over a working v2e (CLAIMED): 0 % if real routing is near uniform, +2 to +4 % if a few experts take 12-25 % of the tokens, +5 to +8 % if routing is as skewed as the prefill board's.** The real EP8 routing is still not measured anywhere.
2. **Scope of v2f: v2e plus one lever, "decode once".** Inside v2e's eager node, an expert with at least 2,048 routes in a pass is decoded once from the bank into a BF16 scratch and multiplied by a BF16 grouped GEMM. Every other expert stays on regrouped WGS, unchanged. Under uniform routing nothing takes the new path, and v2f behaves exactly as v2e.
3. **Mechanism: our own Triton kernels, not a library.** One decoder for the bank layout and one grouped GEMM kernel in two variants, with the WGS kernel's epilogue copied operation for operation (stock's two rounding points, the 2^-14 grid, SiLU, the norm gain). DeepGEMM, quack and FlashInfer's SM90 MoE are all in the judge image (MEASURED, F1), but none hands the FP32 accumulator to our epilogue. Triton is what stock itself runs on this path (its finalize kernel), the judge's Triton version compiles a sketch of the GEMM to Hopper tensor-core code without spills (MEASURED, F14), and the same source runs on this PC. Details in 2.3.
4. **No add-on goes into v2f.** I audited all four (2.4): the DFlash trims are a 10-line loop rewrite and an allocation change (under 0.1 %, DERIVED), `--layernorm-sp-min-tokens` cannot apply on Marlin, the swizzled-scale saving is already in the base for Muse, and the fused router is a new kernel in the decode graph for +0.4 % (CLAIMED) with routing-flip risk.
5. **Order of work. v2e comes first.** v2e is the large, already built gain (CLAIMED +6 to +12 %). Its extension run needs a fourth H200 start with a repaired stock stage. If only one more start can be had, it goes to v2e, not to v2f.
6. **v2f is built now and decided by measurement.** Build and stage 1 run while the probe waits in the queue. Freeze, H200 start and stage 4 only after the probe shows that the node works. A scored run only if v2f's stage 4 beats v2e's by more than 2 %. Otherwise v2e stays the scored patch, because it is the same speed with less code.
7. **Second use of the same code:** if regrouping fails on the H200 but the node works, the constant drops to 1 (every routed expert decoded once, no regrouped launch). CLAIMED 1.3-1.9x over v2d's loop on uniform routing. That is a new md5 and Yannic's call (section 7).
8. **Timeline:** build on Nov 15, reviews overnight, one H200 start and the stage 4 check on Nov 16, verdict on Nov 17, scored run on Nov 17 or 18. **Stop:** no stage 4 pass of a v2f md5 by Nov 18, 18:00 UTC (section 6).

Needs Yannic: the build GO (10.1), and the two priorities in 10.2 and 10.3.

---

## 2. Reasons

### 2.1 Facts

| # | fact | label and source |
|---|---|---|
| F1 | Judge image `f832b5c3`: torch 2.14.1+cu130, triton 3.8.0, flashinfer-python 0.7.2 (has `fused_moe/cute_dsl/sm90_fused_moe.py`), deep_gemm 0.2.3.post2 (dist `sgl-deep-gemm`; `m_grouped_bf16_gemm_nt_contiguous`, `impls/sm90_bf16_gemm.cuh`), quack 0.6.5 (dist `quack-kernels`; `gemm_interface.py`, `gemm_sm90.py`; epilogue rounding default RN), nvidia-cutlass-dsl 4.8.0, tilelang 0.1.12, humming. | MEASURED today, `evidence/judge_image_probe.log` |
| F2 | The judge launches with `--speculative-draft-attention-backend fa4`; `flash_attn/cute/*` (flash_attn_4 4.0.0b37) imports quack. So stock already loads quack and CuTe DSL in the judge. | MEASURED (`serving_api.json` launch args; image file grep); the conclusion DERIVED |
| F3 | Stock Marlin's epilogue: `res = float2num(c)` (FP32 accumulator to BF16), then `res = __hmul2(res, global_scale)` (BF16 x BF16 to BF16). The accumulator sits at 2^-119 x the true value: weights enter as e2m1 x 2^-126, scales x 2^7, global scale x 2^119. | DERIVED from `kernels/jit/csrc/gemm/marlin_moe/marlin_template.h:1615-1632`, `…/marlin/dequant.h:393-411,476-490`, `srt/layers/quantization/marlin_utils_fp4.py:29-60` |
| F4 | The WGS kernel reproduces F3 as `bf16(stock_first_round(acc) * gs)`, with `stock_first_round` = BF16 rounding, or the 2^-14 grid below 2^-7 (true units). Gate, up, the SiLU product and the down output round where stock rounds. v2d passed the judge with it: prefill KL 0.055 (bound 0.11), decode KL 0.019 (bound 0.035). | MEASURED text `P:1362-1363, 1638-1642, 1649-1656`; check 392431a0 |
| F5 | Real global scales are 8.9e-6 to 7.9e-5. The 2^-14 grid applies only where the true GEMM output is below about 6e-7. | MEASURED `serving/REAL_WEIGHTS_2026-10-27.md:40`; DERIVED |
| F6 | One expert: 28.3 MB packed in the bank (27.5 MB with SC6), 100.7 MB as BF16. Regrouped WGS reads the packed expert once per 64 routes. Decode once moves 28.3 + 100.7 + 100.7 = 229.7 MB. Equal at 8.1 jobs = 519 routes. Uniform routing gives T/32 routes per local expert: 512 (sd 22) at 16,384 tokens, 270 at 8,624. | bank bytes MEASURED (`evidence/check_bank_algebra.log`: 18,874,368 + 9,437,184 B; with SC6 18,350,080 + 9,175,040 B); the rest DERIVED |
| F7 | Prefill board, H200, T = 16,384, synthetic skew, 11 experts touched, about 29 k routes (1.8 per token): dequant 438 us (all 32 experts: 1,258 us) + Triton G1 2,988 + G2 1,473 us (590-650 TF) = 5.1 ms, Marlin 11.6 ms. On board inputs (22.5 k routes) Marlin took 9,249 us: about 25 us per 64-row block. quack's grouped GEMM on the same scratch: 755 / 781 TF synthetic, 4,451 us against Triton's 4,534-4,826 us on board inputs. T = 3,012 (experts of 200-1,800 rows): Triton G1 634 + G2 317 us, about 500 TF. Experts of 200-470 rows: about 260 TF (quack). | MEASURED `problems/prefill_layer/NOTES.md:127, 221-223, 281-285, 318-325, 339-344`; the route count, the block cost and the TF at 3,012 DERIVED |
| F8 | WGS on the H200: T = 128 in 175.9 us, T = 256 in 220.2 us. That is about 32 jobs of 4-8 tokens at 5.6-6.9 us each, and 4.0-4.9 TB/s of packed weights: memory-bound. The kernel's cost table puts a 64-token job at 1.81x an 8-token job: 10-12.5 us, 515-640 TF. | MEASURED `dev/kb/serving.md:212`; DERIVED from `WGS_CA / WGS_CB` (`P:1287-1288`) |
| F9 | Workload: first turn 74,160 tokens, then 753 per turn, 13 turns, 220 output tokens. With `--chunked-prefill-size 16384` the first turn is four chunks of 16,384 and one of 8,624. First-turn TTFT p90 at c16 is 84-85 s. | MEASURED check 392431a0 (`shape`, `rungs`); chunks DERIVED |
| F10 | Judge memory, v2d against stock: weight 68.67 / 69.85 GB, KV 38.62 / 37.64 GB, prefill graph 15.75 / 15.79 GB, `startup_available` 20.7 GB, `over_stock_gb` -0.1. | MEASURED check 392431a0 `launch_settings.derived` |
| F11 | The prefill graph's pre-carve is the reserved-memory growth of the last eager warm-up of the first (largest) bucket, per rank. Warm-ups use one dummy input, so every token takes the same 8 experts. | DERIVED `model_executor/runner_utils/pool.py:127-160`, `runner_backend/breakable_cuda_graph_backend.py:113-150`; the routing consequence CLAIMED |
| F12 | The patch already holds an independent inverse of the bank layout in torch (`packing._unpack_expert`, `_gate_up_order`, `_stage_columns`, `_unpack_sc6`, `P:2322-2414`). It is exact but slow (pack + verify about 2 s per layer). | MEASURED source; v2e `REPORT.md` section 4 |
| F13 | An eager node cannot borrow graph-pool memory: the replay holds the pool (`graph_pool_user_scope` raises on a second user). | DERIVED `pool.py:188-210, 324-340`, `breakable_cuda_graph_backend.py:280` |
| F14 | Triton 3.8.0 compiles a sketch of the GEMM of 3.5 for sm_90a: `wgmma … m64n128k16.f32.bf16.bf16` (gate/up) and `m64n256k16` (down), no `mma.sync`, pipelined `cp.async` loads, 0 spill bytes, 255 registers (the maximum), 196,608 B of shared memory (gate/up, 4 stages) and 147,456 B (down, 3 stages). The grid rounding compiles as `cvt.rni.f32.f32`; the add-and-subtract form survives as an `fma` and an `add`. `tl.exp` becomes one `ex2.approx.f32` per element. | MEASURED, CPU only, `evidence/xc_probe_gemm.log` |

### 2.2 Why (A) is small on top of v2e

Per local expert with n routes in one call. All times CLAIMED from the measured pieces in F7 and F8:

| per expert | regrouped WGS (v2e) | decode once + BF16 GEMM |
|---|---|---|
| packed bytes read | 28.3 MB x ceil(n / 64) | 28.3 MB |
| BF16 bytes written and read back | 0 | 201 MB |
| tensor rate | 515-640 TF (64-token jobs) | about 500 TF at 200-1,800 rows, 590-650 TF from 3,000 rows (Triton) |
| time at n = 512 | 120-165 us | about 190 us |
| time at n = 1,024 | 240-330 us | about 300 us |
| time at n = 2,048 | 480-655 us | 435-465 us |
| time at n = 4,096 | 960-1,310 us | 725-790 us |
| time at n = 11,059 | 2,600-3,550 us | 1,800-1,980 us |

Basis: a 64-row slot costs 10-12.5 us of kernel time (F8) plus 5-8 us as its share of the launch (CLAIMED). Decode once costs about 60 us of decode (40 us per expert MEASURED on the checkpoint layout, F7; the bank layout needs more bit work, CLAIMED), n x 100.7 MFLOP at the table's rate, and about 30 us of launches.

Reading:
- **At 512 routes per expert, which is uniform routing at 16,384 tokens, decode once loses.** The BF16 round trip costs what eight re-decodes cost (F6), and a grouped GEMM over 512-row experts runs at about 500 TF (F7), no faster than the kernel's 64-token jobs.
- **From about 2,000 routes it wins:** by 3-34 % at 2,048 routes, 18-45 % at 4,096, 24-49 % at 11,059 (DERIVED from the table's ranges).
- So (A) for every expert would be no faster than regrouping on uniform routing (CLAIMED 5.5-6.6 ms against 4.3-5.8 ms at 16,384: 32 experts at the table's 512-route row, plus about 0.5 ms of planning and finalize), with a second arithmetic to qualify. That is no reason to replace v2e. The gain sits in hot experts only.
- **Why hot experts may still matter:** all ranks meet at the collectives, so a layer runs at the speed of the busiest rank, and the busiest rank is the one that owns hot experts. A rank with two experts of 4,000 routes carries about 22 k routes instead of 16 k; decode once cuts its MoE time by 8-15 % (CLAIMED).
- **One observation speaks for some skew.** Under uniform routing the same model puts v2d's chunk loop at 8.6-10.3 ms per layer at 16,384 tokens (43 launches, each streaming all 32 experts) and stock Marlin at 6.6-7.5 ms (about 260 blocks at 25 us, F7, plus its activation and finalize kernels). v2d's first turn would then be 8-15 % slower than stock. The judge measured 1.01x (check 392431a0). Either the model overstates the loop, or real chunks touch fewer experts than 32, which is what makes the loop's launches cheap. The second reading means hot experts exist. CLAIMED; it is an inference, not a measurement of routing.

### 2.3 Mechanism for the GEMM

| criterion | DeepGEMM `m_grouped_bf16_gemm_nt_contiguous` | quack 0.6.5 varlen GEMM | FlashInfer SM90 CuTe MoE | **own Triton kernel (chosen)** |
|---|---|---|---|---|
| in the judge image | yes (F1) | yes (F1), and loaded by stock (F2) | yes (F1) | Triton 3.8.0 (F1); stock's own finalize is Triton |
| speed evidence on an H200 | none | 755-781 TF at 16,384, about 500 TF at 3,012 (F7) | none | 590-650 TF at 16,384, about 500 TF at 3,012 (F7) |
| stock's first rounding | inside the library, plain BF16 | inside the library, RN BF16 (F1) | not reproducible: SiLU is fused before any BF16 rounding, no global-scale step | in our epilogue: the WGS kernel's `stock_first_round`, operation for operation |
| the 2^-14 grid (F4) | lost (BF16 output) | lost (BF16 output) | lost | kept |
| the global-scale product and SiLU | a separate pass over the 8,192-wide output | a separate pass | cannot match | same epilogue |
| layout | rows padded per expert to its alignment, A pre-gathered | no padding, gathers A | needs gate/up interleaved at 32 columns: a second layout in the scratch | natural gate / up rows, gathers A |
| local test on this PC (sm_120) | none: SM90 / SM100 kernels | runs through a different kernel file (`gemm_sm120.py`) | none | the same source runs here |
| own JIT and cache | nvcc JIT, own cache dir, unproven in the judge sandbox | CuTe DSL, about 1-1.5 s per config (MEASURED on the board) | CuTe DSL | Triton: stock's finalize on this path uses it; version 3.8.0 compiles the sketch to wgmma (F14) |
| stream and graph behaviour inside our eager node | not known | not known | not known | as v2e's finalize kernel |

Labels for this table: presence, versions and speeds are MEASURED as cited. DeepGEMM's padding and gather rules and FlashInfer's fused activation and interleaved layout are CLAIMED from the borrow search (`dev/research/BORROW_20261114/grok.md`, `web.md`); I did not read those two libraries' sources.

- **Is a library "close enough" for the agreement gate?** Probably yes for DeepGEMM or quack with a separate scale pass: both rounding points would be stock's, and the lost 2^-14 grid touches outputs below 6e-7 only (F5). But "probably" would be first tested in stage 4, and neither library lets one oracle cover both paths.
- **Why Triton wins the choice:** the decode-once rows become the same function of the accumulator as the WGS rows (F4). v2d's oracle (`selftest._oracle_expert`) then covers the new path, the per-token finalize stays byte-identical to v2e's, and everything except speed can be proven on this PC, on real weight slices too.
- **Cost of the choice:** about 15 % of the hot experts' GEMM time against quack (F7). quack stays the documented follow-up for after the track.

**How the rounding is proven locally first** (tests in 3.8): (a) inputs built so that every partial sum is exact in FP32, so the result does not depend on summation order and must equal the oracle bit for bit, including BF16 ties and the 2^-14 grid; (b) random inputs against the oracle on v2d's fixture statistic and bounds; (c) the decoder against `_unpack_expert` and the reference dequant, bit for bit, on full experts in both SC6 states.

### 2.4 Add-ons, audited and left out

| add-on | finding | label |
|---|---|---|
| DFlash "fill decode-prep length buffers in bulk" (`e32f88502e`) | One file, +10 / -21 lines: a loop over the batch's requests (at most 32) becomes list comprehensions. It applies cleanly at 297e54fd. Saves tens of microseconds on a step of about 90 ms at c32: under 0.1 %. | diff MEASURED (`evidence/upstream_commits.log`); size DERIVED |
| DFlash headroom pages (`3830fb0713`) | Changes KV allocation (2 extra pages per request on allocating steps). The judge runs `page_size` 1. Gain not established, memory behaviour changes. | diff MEASURED; judgment CLAIMED |
| DFlash simulated acceptance (`91fd917a66`) | A benchmark feature (simulated acceptance). Not on the serving path. | diff stat MEASURED |
| `--layernorm-sp-min-tokens` (`a8ff994853`) | Sequence-parallel prefill dispatches experts through the TRT-LLM runner and raises on Marlin: "Launch without sequence-parallel prefill on SM80-SM90". Not usable on the H200. | DERIVED `srt/layers/muse_spark/muse_spark_fp4_moe.py:270-277`, `srt/arg_groups/layernorm_sp_hook.py` |
| skip swizzled block scales (`c69fb82a56`) | Muse's Marlin path already sets both to `None` at the base. Nothing to free. | DERIVED `muse_spark_fp4_moe.py:195-197` |
| fused router for 8 < T <= 256 | Stock: two cuBLAS GEMMs (hi, lo) with FP32 output, an add, then the routing op, on a side stream (`srt/models/muse_spark.py:240-245, 825-838`). A fused kernel changes FP32 summation order, so near-tie routes can flip; it sits inside the captured decode graph. +0.4-0.5 % CLAIMED (Opus L5). | source DERIVED; gain CLAIMED |

Each of these would also first run for real in stage 4, in the same check as the main lever. A failure there costs the check and about 15 h. None is worth that.

---

## 3. Build spec (for Opus)

Base: v2e's tree (`eaeb7407`). **`csrc/`, `finalize.py`, `plan_routes`, `count_routes`, `copy_route_rows`, the launch loop and every base-file edit of v2e stay byte-identical.** Stage 1 proves it (T9). Build with an edit script on a v2e tree, as v2e was built on v2d.

### 3.1 Files

| file (under `srt/layers/moe/muse_spark_wgs/`) | change |
|---|---|
| `decode.py` (new) | Triton kernel `_decode_block_kernel`; `decode_experts(bank, experts, out, *, gated, sc6)` |
| `gemm.py` (new) | Triton kernel `_expert_gemm_kernel` (constexpr `GATED`); wrappers `gate_up_silu(...)` and `down_gain(...)` |
| `runner.py` | constants `DECODE_ONCE_MIN_ROUTES`, `DECODE_GROUP`, `GEMM_ROWS`; the process list `DECODE_ONCE_FAILED`; `FastMoe.sc6` and `FastMoe.prmt`; `decode_once_experts`, `plan_hot_rows`, `_decode_once`; the hot part of `_regroup_pass`; a `min_routes` argument on `run_regrouped` |
| `selftest.py` | `check_decode(fast, layer)`, `decode_once_statistic(fast, layer)`, `check_decode_once(...)`, `DECODE_ONCE_BOUND = MIXED_BOUND` |
| `admission.py` | `_check_decode_once` (once per build, SC6 state and process); the summary text and its state; `FastMoe.sc6` and `FastMoe.prmt` set from the values the banks were built with (`P:173-174, 195`) |
| `__init__.py` | the module list names decode and gemm |

No base file changes beyond v2e's. No new CUDA, no second build.

### 3.2 Constants, each from a rule

| constant | value | rule |
|---|---|---|
| `DECODE_ONCE_MIN_ROUTES` | `32 * JOB_TOKENS` = 2,048 | Decode once when an expert has at least 32 full jobs in the pass: four times the point where one decode moves as many bytes as re-streaming (F6: 8.1 jobs). The factor of four is the first size where the model shows a clear win (2.2). The H200 run reports the measured crossover. |
| `DECODE_GROUP` | 2 | Experts decoded per scratch fill: 201 MB. Larger groups save nothing (experts run one after another) and cost memory. |
| `GEMM_ROWS` | 128 | Row tile of the BF16 GEMM, from the measured board configuration (F7). Hot experts' rows are padded to it. |
| GEMM tiles | gate/up 128 x 128 x 64, 8 warps, 4 stages, row group 8; down 128 x 256 x 64, 8 warps, 3 stages, row group 8 | The configurations measured on the H200 (`NOTES.md:222, 227`). "Row group 8": eight row tiles of an expert take the same weight tile one after another, so it is read from HBM once and then from L2. One configuration for every call. |

The functions take the threshold as an argument with the constant as default (`min_routes`), so the harness can run 1, 1,024 and "never" without editing the patch.

### 3.3 Data flow in `_regroup_pass`

After `count_routes` (the one sync, unchanged):

1. `hot = decode_once_experts(fast, host_counts, min_routes)`: the local experts with at least `min_routes` routes in this pass, ascending. Empty if `DECODE_ONCE_FAILED` or the layer is not `prmt` (3.4). **Empty means the pass is v2e's, statement for statement.**
2. **Cold plan:** `plan_routes` unchanged, called with the hot experts masked out (`le` set to `LOCAL_EXPERTS` on their entries, their counts zero). It yields `rows_cold`, `row_token`, `row_ids`, `row_tw` and `pos` for the cold routes.
3. **Hot plan:** `plan_hot_rows(le, counts, hot)`: the hot routes in (expert, token, slot) order from one more sort of unique keys. Each hot expert's rows are padded to `GEMM_ROWS` (padding rows point at token 0, as in `plan_routes`). It returns `rows_hot`, `hot_token [rows_hot]`, `tile_expert [rows_hot / GEMM_ROWS]` (index of the tile's expert in `hot`; the GEMM takes it relative to its group), `first_row` per hot expert, and `pos_hot [M, 8]` (row + `rows_cold`, or -1).
4. **Fit or split:** if `rows_cold + rows_hot > REGROUP_MAX_ROWS`, split the tokens in half as v2e does. Each half decides its own hot set from its own counts.
5. `pos = where(pos_cold >= 0, pos_cold, pos_hot)`. `regroup_rows_cap` stays unchanged. `Y` gets `max(regroup_rows_cap(m), rows_cold + rows_hot)` rows: hot experts pad to 128 instead of 64, so a small split pass with hot experts can need up to 64 rows more per hot expert than v2e's bound. The split rule keeps it at or under `REGROUP_MAX_ROWS`, and every pass without a hot expert allocates exactly v2e's size.
6. **Cold rows:** v2e's launch loop over rows `[0, rows_cold)`, unchanged.
7. **Hot rows:** `_decode_once(fast, x, hot, plan, y[rows_cold:])`. For each group of at most `DECODE_GROUP` hot experts:
   - `decode.decode_experts(fast.weights[0], group, wbuf13, gated=True, sc6=fast.sc6)` and the same for `fast.weights[2]` into `wbuf2`;
   - `gemm.gate_up_silu(x, hot_token[r0:r1], wbuf13, tile_expert, gs13[group], out=abuf[r0:r1])`;
   - `gemm.down_gain(abuf[r0:r1], wbuf2, tile_expert, gs2[group], fast.norm_weight, out=y_hot[r0:r1])`.
8. **Finalize:** `finalize.route_norm_weighted_sum(y, pos, tw, out, eps)`, unchanged.

Buffers allocated in the pass, and only if `hot` is not empty: `wbuf13 [DECODE_GROUP, 8192, 4096]`, `wbuf2 [DECODE_GROUP, 4096, 4096]`, `abuf [rows_hot, 4096]`, all BF16.

### 3.4 The decoder (F9 of the v2e decision)

- **Contract:** `out[i, r, k] = e2m1(code) * e4m3(scale byte)` for expert `experts[i]`, in the checkpoint's row and K order, as BF16. The product has at most six significant bits and, on a `prmt` layer, lies in 2^-7 to 2,688 or is zero, so it is exact in BF16 and always normal (DERIVED). The global scale is not applied here.
- **Layout to invert** (`_wgs_copy`, `P:2239-2266`): per expert `[256-row unit ub][stage st (16)][warpgroup q (4)][8,192 code bytes, then 1,024 scale bytes (768 with SC6)]`. A block (ub, st, q) holds 64 bank rows x 256 columns. **These formulas are MEASURED:** `evidence/check_bank_algebra.py` decodes the packer's output with them and gets the input back, codes and scales, for down and gate/up, with and without SC6.
  - Bank row `256 ub + 64 q + 16 warp + 8 h + g`. Native row = `packing._gate_up_order` of it for gate/up (the same list the packer uses), identity for down.
  - Word index in the block: `((grp * 4 + warp) * 32 + (4 g + t)) * 4 + j`, 2,048 int32 words.
  - One word holds eight codes, for `h`, `q'`, `e` in {0, 1}: bit b of the code is word bit `packing._CODE_BIT[h + 2 q'][e][b]`.
  - Native column `256 st + 64 t + 16 j + 4 grp + 2 q' + e`. In stage-position terms this is a fixed shuffle of the 8-bit index: position `[grp, j, q', t, e]` goes to column `[t, j, grp, q', e]`.
  - Scale byte at offset `(((warp * 8 + g) * 4 + t) * 4 + j) * 2 + h` after the codes: row as above, block `16 st + 4 t + j`. With SC6: the planes of `_unpack_sc6`.
- **Kernel shape (a suggestion; any shape that meets the contract, T1 and T10 will do):** one program per (expert, unit, stage, q) block. It loads the block's 2,048 words and its scale bytes, extracts codes with shifts and masks, and decodes with integer and FP32 arithmetic only (no table gather). It brings K into native order with a static reshape and permute, so stores run contiguously along K, and stores 64 rows x 256 columns to `out` through a 64-entry row-map load. The gate/up row map (8,192 int32, 32 KB per device) is built once from `packing._gate_up_order`. Experts with a count of zero are never decoded: the host passes only the group's experts.
- **Which layers:** decode once is enabled for a layer only if `prmt` holds, the flag admission already computes (`packing.scales_prmt_exact`: every scale byte a positive normal e4m3 value, 0x08..0x7E; `P:173`). A layer without it keeps its hot experts on regrouped WGS. All 20 real items of the third start are `prmt=1 sc6=1` (MEASURED, `h200/results/m0e_20261114T203045Z/raw_results/20_part_b/run/items/`), so SC6 is the layout that matters; the plain layout is covered by synthetic tests.
- **Exactness:** e2m1 from its 4 bits; e4m3 as `(8 + mantissa) x 2^(exponent - 10)`, which is all a `prmt` layer can hold. Both in integer and FP32 arithmetic, then one exact conversion to BF16.
- CLAIMED cost: 50-70 us per expert on the H200 (the checkpoint-layout kernel measured 40 us, F7). The H200 run measures it.

### 3.5 The GEMM kernel and the numerics contract

`_expert_gemm_kernel`: one program per (row tile of `GEMM_ROWS`, column tile). The tile's expert comes from `tile_expert`. The A rows are gathered through `hot_token` (gate/up) or read in place (`abuf`, down). `acc = tl.dot(a, trans(w), acc)` over K with BF16 operands and an FP32 accumulator. The gated variant runs two accumulators, gate rows `n` and up rows `4096 + n`, on the same A tile.

Epilogue, per element, **the WGS kernel's operations in the same order** (`P:1638-1656`):

- `sfr(v) = where(|v| < 2^-7, rint(v * 2^14) * 2^-14, bf16(v))`, with round-half-even for the grid (PTX `cvt.rni.f32.f32` through inline asm, or the 1.5 x 2^23 add-and-subtract form; a test pins the choice).
- **gate/up** (`gs` = `fast.w13_global_scale[e]`, the gate column for both halves, as stock):
  `g = bf16(sfr(acc_gate) * gs)`; `u = bf16(sfr(acc_up) * gs)`; `abuf = bf16(g / (1 + exp(-g)) * u)`.
- **down** (`gs` = `fast.w2_global_scale[e]`, `w = bf16(1 + float(norm_weight[n]))`):
  `y = bf16(sfr(acc) * gs)`; store `y * w` as FP32 into the route's row of `Y`.
  This is exactly what the kernel leaves in `ybuf` (`P:1655-1656`), so the finalize needs no change.

Contract:
- **Weights:** the exact NVFP4 values, as BF16, at true scale. No requantisation, no folded global scale.
- **Activations:** BF16 at every boundary where stock has BF16: the GEMM1 output, the SiLU product, the GEMM2 output.
- **Rounding points:** stock's two per completed GEMM (F3), including the 2^-14 grid.
- **What differs from the WGS rows:** the order of FP32 partial sums inside a GEMM, and `tl.exp` instead of `__expf`. Both are the class of difference v2d already has between widths. The H200 run measures them against stock (4.4).
- **Lossless rule:** no precision, rounding point or work is removed. Padding rows add work.
- **One layout (B3):** the bank stays the only stored layout. The scratch is rebuilt per call, shared by all layers, and nothing in it outlives the call.
- **Deterministic:** no atomics; each output element is written by one program.

### 3.6 Memory

| item | size | when |
|---|---|---|
| `Y` | 403 MB at the cap, as v2e | transient |
| `wbuf13`, `wbuf2` | 2 x 67.1 MB + 2 x 33.6 MB = 201 MB (DERIVED) | transient, only in a pass with a hot expert |
| `abuf` | 8,192 B per hot row: 66 MB for 8,000 rows, 201 MB at the row cap (DERIVED) | transient, same |
| second sort, `pos_hot`, tile table | under 12 MB at 16,384 tokens (CLAIMED) | transient |

- **Peak of one call:** at most about 817 MB against v2e's 406 MB, typically about 670 MB when a hot expert exists, and exactly v2e's when none does (DERIVED from the table).
- **Nothing persistent, nothing before KV sizing.** The transients come from the allocator's headroom, as v2e's `Y` does. The judge reports 20.7 GB available at startup (F10).
- **Graph pool (F11):** in the warm-ups every token takes the same 8 experts, so a rank that owns some of them runs the hot path there. Its transients may add to that rank's pre-carve. v2d dropped stock's 3.2 GB of Marlin caches at the same place and the prefill graph number moved by 0.04 GB only (F10), so the peak lies elsewhere and I expect no growth (CLAIMED). Worst case that rank's KV pool loses about 0.4 GB more than under v2e. Stage 4 checks `token_capacity` (5).
- **Rule check:** v2d is at -0.1 GB (MEASURED). v2e's number arrives with the probe. v2f adds at most 0.41 GB to whatever v2e shows. Limit +2 GB.
- Borrowing graph-pool memory is not possible from inside the node (F13).

### 3.7 Graph node, load-time checks, startup, summary line

- **Graph and node: no change.** v2e's node, its predicate, its capture stub and the break count stay as they are. The hot path runs inside the node body (`_large_call_impl` -> `forward_regrouped` -> `_regroup_pass`). In the capture pass the stub runs, as in v2e. In the warm-ups the hot path runs for real on the ranks that own the dummy input's experts (F11).
- `check_decode`: where the checkpoint tensors still exist (admission, before v2d frees them), decode local experts 0 and 31 of the layer from its banks and compare with the checkpoint dequant **bit for bit**. Once per (build, SC6 state, process). It compiles the decoder.
- `check_decode_once`: the regroup check's 1,536 synthetic tokens through `run_regrouped` with `min_routes=1` against the chunk loop, on `mixed_statistic`, bound 2^-4 (a plumbing bound, as for regrouping). It compiles both GEMM variants. Once per (build, process), after the regroup check.
- **Allocator rule:** both checks' buffers follow v2d's rule: allocated after the layer's banks, compared in pieces of at most 64 MB, released and the cache emptied before the hook returns. The M4 replay must stay under its 64 MiB bound (T11).
- **Failure of either** (or any exception): a warning, a reason appended to `runner.DECODE_ONCE_FAILED`, and hot experts stay on regrouped WGS for the process. The fast path and regrouping stay on. The node's break count cannot change: the predicate is not touched.
- **At run time** an error in the hot path raises, as every v2d path does.
- **Startup:** three or four Triton kernels more, compiled on all ranks in parallel: CLAIMED +10 to +20 s on v2d's 381 s (MEASURED). No new build.
- **Summary line** (still one line per rank, after KV sizing): v2e's text plus `; experts with %d routes or more in such a call decode once to bf16: %s`, with the states `on`, `off (no fast layer)`, `off (the load-time check failed)`.
- **Patch size:** CLAIMED +25 to +32 KB, about 210 KB of 400 KB.

### 3.8 Tests (stage 1; every one must exit 0)

| # | test | where |
|---|---|---|
| T1 | `decode_experts` equals `_unpack_expert` + the reference dequant bit for bit: full gate/up and down experts, random codes and every scale byte a layer can hold (0x08..0x7E; with SC6 0x40..0x7E), both SC6 states, groups of 1 and 2 | local GPU through `dev/gpurun` |
| T2 | the same on **real slices** (at least one layer of each SC6 state, experts 0 and 31), if slices are on this PC or can be re-cut within the CPU rule; otherwise reported as not run | local GPU |
| T3 | exact-arithmetic GEMM cases: inputs whose partial sums are all exact in FP32 (small integers times powers of two). Gate/up and down outputs equal the oracle (`selftest._oracle_gemm`, `_oracle_expert`) bit for bit, including BF16 ties, values on both sides of 2^-7, and grid ties | local GPU |
| T4 | random-input GEMM against the oracle on v2d's fixture statistic and bounds (clean and planted: wrong scale, wrong expert tile, gate/up swapped) | local GPU |
| T5 | `plan_hot_rows` and the merged `pos`: every local (token, slot) appears once; hot rows in expert order, padded to 128; cold plan equal to `plan_routes` on the masked input; splits terminate and respect the cap; `min_routes` in {1, 1,024, 2,048, never}; M from 1 to 16,384; six routing sets | CPU |
| T6 | the whole `run_regrouped` with a stand-in launch and torch stand-ins for decode and GEMM: equals the direct per-token formula bit for bit; with `hot` empty it makes exactly v2e's calls (call log compared) | CPU |
| T7 | the real Triton kernels inside `run_regrouped` with the stand-in WGS launch (`min_routes=1`, so no WGS row is needed): result against the oracle, statistic within bound | local GPU |
| T8 | negative controls: a shifted `pos_hot`, a swapped `tile_expert`, a skipped group, the K shuffle dropped in the decoder, `gs2` used for gate/up, the grid branch removed. Each makes its test fail | CPU and local GPU |
| T9 | byte-identity proof against v2e: `csrc/`, `finalize.py`, `plan_routes`, `count_routes`, `copy_route_rows`, the launch loop statements, the five base files | CPU |
| T10 | sm_90a cross-compile of the three Triton kernels with Triton 3.8.0: the GEMM uses wgmma, no spills, register counts recorded; the decoder's stores are vector stores along K. The sketch already sits at 255 registers (F14), so the real kernel must be watched for spills | CPU |
| T11 | all v2e tests, `check_patch.py`, `make_tree.sh`; the M4 replay with the new load-time checks (stranded memory under 64 MiB); peak transient memory measured as in v2e's 4b | CPU and local GPU |

Local GPU tests cannot run the WGS kernel (sm_90a). Unlike v2e, **the new arithmetic itself runs on this PC**: decoder and GEMM are the same Triton source on sm_120. Only its speed, its sm_90 code and its agreement with the WGS rows wait for the H200.

### 3.9 Review focus

- The epilogue against `P:1638-1656`, operation by operation; the grid rounding mode.
- The decoder's index algebra against `_wgs_copy` and `_unpack_expert`, both SC6 states.
- With `hot` empty, can any statement of the pass differ from v2e's? (T6, T9)
- The size of `Y` with hot experts padded to 128 rows; splits with hot experts.
- Nothing reads `fast_moe`, counts or failure flags outside the node body (F8 of the v2e decision).
- Buffers: allocated per pass, nothing kept, nothing before KV sizing.

---

## 4. The H200 start

One start, one VM session, sealed under `h200/spec/RUN_TEMPLATE.md` on the v27 harness. Expected about 30 GPU-min (CLAIMED), cap 50. Stages 2b and 3 need Yannic's GO as always.

**Fewest starts:** if v2e's fourth start has not run when v2f is frozen, one combined session can carry both md5s: everything v2e needs first (its stage 2b arm, Part B and extension), then v2f's. CLAIMED about 45 GPU-min, cap 60. A loss in the second half then still leaves v2e complete. Whether to combine is T3's operational call with Yannic's GO.

### 4.1 Harness repairs before any start (they also block v2e's fourth start)

- The stock stage ran into its cap (240 s, budget 210 s) and took the whole extension with it (MEASURED). Inputs must be written by their own stage, before stock. The stock stage must record each finished case as it goes, and its budget must come from a rate measured in its first case, with fewer cases if needed.
- Later stages must fail per case, not as a whole, when one stock case is missing.
- Under the 11-13 review-gate rule these are harness findings: they block a start only where they could give a false verdict.

### 4.2 Order and inputs

1. Stage 2b on the tiny model (stock, stock, patched), as for v2e.
2. Stage 3 Part B as for v2d and v2e: 20 held-out items, planted kernel defects.
3. The extension: items L59.r0, L59.r2, L6.r3, L38.r1 (all real items seen so far are SC6; the plain layout is tested on synthetic bytes in stage 1).
   - Shapes 8,192 and 16,384 for every rule; 4,096 and 12,288 report only.
   - Routing sets: **U** uniform; **S** the board's skewed counts scaled to T (at 16,384: 11,059 / 3,799 / 3,496 / 1,748 / 1,004 / …); **Z** uniform plus one expert at exactly 2,048 routes; **A** all-local; **R** real router weights on proxy activations (report only).
   - Arms: **L** chunk loop, **G** regrouping only (`min_routes` = never), **H** the patch's default, **D** decode once for every expert (`min_routes=1`, report only), **M** stock Marlin.

### 4.3 Speed (clean, unprofiled replays; A/A arm G vs G; balanced order; clock gate; a separate nsys pass on G and H)

| rule | condition |
|---|---|
| Q-S0 regrouping itself (v2e's S1 on these bytes) | `L / G >= 1.60` on U and `>= 1.25` on S at 16,384. It gates only if v2e's own extension has no verdict by then; otherwise report only |
| Q-S1 no change where nothing is hot | on U at 8,192 and 16,384: H launches no decode or GEMM kernel, and `abs(H / G - 1) <= 0.03` |
| Q-S2 the lever | on S: `G / H >= 1.15` at 16,384 and `>= 1.05` at 8,192 |
| Q-S3 no loss at the threshold | on Z at 16,384: `H <= 1.03 x G` |
| Q-STOP | `G / H < 1.05` on S at 16,384, or Q-S1 or Q-S3 fails |
| between GO and STOP | to Yannic with the table; no check until he decides |

Report: the decode time per expert; the GEMM rate per expert size; the measured crossover (per-expert time of G and D at 512, 1,024, 2,048, 4,096 routes); D against G on U; M at every shape; the per-operation table and the lane diagram from the nsys pass.

If the crossover lies well below 2,048, a lower constant is a new md5 and needs stage 2b again. That fits only the reserve day of section 6, and it is Yannic's call.

### 4.4 Numerics against stock (per item; sets S and Z at 8,192 and 16,384, where the hot path runs)

`d(a, b)` = relative L2 over the whole output in FP64; `rowmax` = the largest per-token value.

| rule | condition |
|---|---|
| Q-N0 the decoder on real bytes | `decode_experts` of all 32 experts of the item equals the checkpoint dequant bit for bit, gate/up and down |
| Q-N1 same distance to stock as regrouping | `d(H, M) <= 1.25 x d(G, M)` and `rowmax(H, M) <= 1.5 x rowmax(G, M)` |
| Q-N2 plumbing | `d(H, G) <= 2.5 x d(G, M)`; the same for D on U |
| Q-N3 planted defects | another expert's weights in the scratch; `pos_hot` shifted by one; `gs2` used for gate/up; one block's K shuffle dropped. Each gives `d(H, G) >= 25 x d(G, M)` |
| Q-N4 | no nonfinite value; tokens without a local route are exactly +0 |
| Q-N5 load-time checks | `check_decode` passes; `decode_once_statistic` is at most half its bound; the regroup statistic likewise |
| Q-N6 regrouping on these bytes | v2e's N1 and N2 for G on U at 16,384 (gating as Q-S0) |

### 4.5 Graph, soak, memory

- B1, B2 as in v2e's 4.5, with H on S.
- K1: 2,000 queued H calls at 8,192 and 300 at 16,384 on S, every output bit-identical to the first synced call. The same counts for G on U (v2e's K1, which has not run yet).
- K2: set A at 16,384 completes through the split, within Q-N2.
- M1: `max_memory_allocated` growth of one H call at 16,384 is at most 900 MB on S and on A, and at most 450 MB on U.

A failed rule in 4.4 or 4.5 is a stage 3 FAIL for this md5 and goes to Yannic as written.

### 4.6 If no H200 can be had

Under the "No H200" rule, with Yannic's record for the named md5: T1-T4 and T7 on real slices on this PC are real evidence for the new arithmetic (same Triton source), which v2e's CPU replacement could not offer for the sm_90a kernel. Speed stays unknown; stage 4 is then the first speed measurement.

---

## 5. Stage 4 (`okc serve check --users 16`) and the scored run

`STAGES.md`'s four conditions, plus:

| rule | condition | basis |
|---|---|---|
| C1 | `at_stock_point` at least v2e's stage 4 value + 0.02; if v2e has none, at least 1.16 | c16 spread 0.3-0.7 % (MEASURED); 2 % is the smallest gain worth more code |
| C2 | `ttft_first_p90` ratio at most v2e's, and no `ttft_over` | the lever acts on the first turn |
| C3 | `token_capacity >= 1,925,000`, GPU memory at most +1.0 GB over stock | stock 1,889,034, v2d 1,976,310 (MEASURED) |
| C4 | the kept log shows the summary line of all 8 ranks, both states `on` | |
| C5 | report prefill KL and top-1 next to v2d's 0.055 / 0.84 and v2e's | bound 0.11, floor 0.62 |

- C1-C4 met: scored run with Yannic's OK and the two reviews.
- Correctness passed but C1 missed: the hot path found nothing to do or gave nothing. **v2e stays the scored patch.** This is the expected result if real routing is near uniform, and it is not a failure of the patch.
- Correctness failed: v2f is dropped (section 6).

---

## 6. Timeline and stop rule

All times UTC. CPU work throttled to cores 6, 7, 14, 15: I count stage 1 at 1.5-2 h per full run (v2e's took 32 min unthrottled, MEASURED).

| when | what |
|---|---|
| Nov 15, 01:00-20:00 | Opus builds v2f (after Yannic's GO). T1-T8 first on the decoder and the GEMM, then the runner, then the full stage 1. |
| Nov 15, about 12:00 | The probe 8b42cf39 returns. Gate G0 (section 7). v2e's own next steps (repaired harness, fourth start, stage 4) are T3's and come first. |
| Nov 15, 20:00 - Nov 16, 06:00 | Reviews of the bytes: Sol and Opus, in parallel. At most two FIX FIRST rounds, then back to me. |
| Nov 16, 06:00-12:00 | The sealed job (v27's harness with 4.1's repairs and 4.2-4.5), its review under the 11-13 rule, price check, Yannic's GO, one start. |
| Nov 16, by 14:00 | Stage 4 check queued (GO). Result about Nov 17, 05:00. |
| Nov 17 | Verdict by section 5. Scored run on the Nov 17 or Nov 18 slot, whichever v2e does not need. |
| Nov 18 | Reserve: one repair of the patch (new md5, all stages again) is possible only if its stage 4 can be queued by Nov 18, 03:00. |
| Nov 19, 10:00 | The last moment I would queue any scored run (the brief's limit is 12:00; the queue is about 15 h and the track closes Nov 20, 08:00). |

**Stop rule. Drop v2f and keep v2e (or v2d) when:**
1. **Probe:** the node does not work in the judge (section 7, row 4; row 3 if the cause lies in the node or the finalize). Nothing in v2f can run without it. If the probe has not returned when the build is ready, the freeze waits for it and rule 5 decides.
2. **Build:** stage 1 has not passed by Nov 16, 06:00, or a tagged review finding needs a redesign of the decoder or the epilogue.
3. **H200:** Q-STOP, or any rule of 4.4-4.5 fails, or stage 2b / 3 fails. No re-run to turn it into a pass.
4. **Stage 4:** correctness fails, the server does not start, a `ttft_over` appears. C1 missed means v2e is scored instead.
5. **Clock:** no stage 4 pass of a v2f md5 by Nov 18, 18:00.
6. **Capacity:** whenever v2f competes with v2e for an H200 start, a reviewer or Yannic's attention, v2e wins.

---

## 7. How v2f adapts to v2e's outcomes

**Gate G0, at the probe result (before v2f is frozen):**

| # | probe 8b42cf39 (c16) | meaning | v2f |
|---|---|---|---|
| 1 | passes; first-turn TTFT at most 0.97x stock | the node and regrouping work in a real server (whether v2e itself goes on is its own rule C2, at 0.95) | Freeze with `DECODE_ONCE_MIN_ROUTES = 2,048` and go on. The ratio cannot tell uniform from skewed routing: regrouping has Marlin's block count with a cheaper block, so 0.82-0.92 is expected either way (CLAIMED). Stage 4 of v2f against v2e is the test. |
| 2 | passes; first-turn TTFT above 0.97x | regrouping did not engage or gives nothing | Read the summary line. State `off`: the load-time regroup check failed on real hardware; that is a v2e repair, and v2f waits for it. State `on`: regrouping is slow in the judge; wait for the H200 numbers of G and D before freezing anything. |
| 3 | correctness fails | regrouping's rows, the finalize or the node replay is wrong | No freeze until the cause is known. If it is the finalize or the node, v2f shares it. |
| 4 | server does not start, hangs, crashes, or `ttft_over` | the eager node fails in a real server | v2f is dead: it lives in the same node. The scored patch stays v2d. Nothing in this design helps; a graph-capturable large-call path is too large for the days left. |

**v2e's stage 3 extension (fourth start):**

| outcome | v2f |
|---|---|
| PASS | v2e goes to stage 4 and a scored run. v2f follows as the upgrade, on its own start. |
| S-STOP: regrouping too slow on U | Arm D is measured on v2f's start. If D is at least 1.4x the loop on U and on S, the candidate becomes v2f with `DECODE_ONCE_MIN_ROUTES = 1` (no regrouped launch; CLAIMED about 6 ms at 16,384 against the loop's 8.6-10.3). New md5, all stages, Yannic's call. |
| a numerics rule fails for regrouping | A plumbing error. Repair in v2e; v2f rebases on the repaired bytes. |
| K1 fails: the kernel races under back-to-back launches | Regrouped launches are unsafe. Same answer as S-STOP: `DECODE_ONCE_MIN_ROUTES = 1`, which launches the WGS kernel nowhere in the node. |
| still blocked by preemptions | v2e cannot be scored without stage 3 or Yannic's "No H200" record. v2f's own stage 3 is blocked the same way; 4.6 says what the PC can replace. With one start left, it is v2e's. |

---

## 8. Risks

| # | risk | size | answer |
|---|---|---|---|
| R1 | Real routing is near uniform and the hot path never runs. | likely enough to plan for | By design v2f then equals v2e; C1 keeps v2e as the scored patch. The cost is one build, one start and one check. |
| R2 | The decoder is slower on the bank layout than modelled (bit work, permuted stores). | medium | The threshold has a factor of four; Q-S3 and the crossover report. |
| R3 | Triton 3.8.0's sm_90 code for the GEMM is slower than the board's (another image). | medium to low: it uses wgmma and does not spill (F14) | T10 locally; Q-S2 on the H200. |
| R4 | A rounding detail differs from the WGS rows (grid rounding mode, `tl.exp`). | low | T3 bit for bit; Q-N1. |
| R5 | Transients raise one rank's pre-carve and the KV pool shrinks. | small | C3; nothing persistent. |
| R6 | The schedule: v2f needs its own start and check while v2e still needs both. | the largest | Stop rule 6. |
| R7 | PR quality: a third arithmetic path (stock, WGS, BF16) for one model. | medium | It ships only with a measured gain (C1); the PR text states the byte rule and that the path is idle on balanced routing. |
| R8 | Splits halve the counts, so a busy rank's expert with 2,048-4,095 routes in the call misses the hot path. | small | Reported in K2 and the crossover table; a later constant, not this patch. |

---

## 9. What I did not verify

- **Any speed of regrouping or of decode once on the judge's image.** The table in 2.2 is a model from the prefill board (another image, board weights, checkpoint layout) and from WGS decode timings.
- **The real EP8 routing.** Everything about the size of the gain rests on it.
- The GEMM's speed with Triton 3.8.0. The sketch compiles to wgmma without spills (F14); whether it reaches the board's rate is first seen on the H200. The sketch was never run.
- The decoder as a Triton kernel. Its index formulas are checked on CPU (`evidence/check_bank_algebra.log`); the kernel, its speed and its store pattern are not. T1 is the proof for the kernel.
- How the judge computes `over_stock_gb`, and whether transients count. v2e's probe will show it for `Y`.
- That warm-up routing is degenerate (F11): read from the capture loop, not run.
- quack's and DeepGEMM's behaviour inside our node. I only confirmed they are in the image and read quack's rounding default.
- The add-on gains: I read the diffs and the source, measured nothing.
- The live organizer rules: I used the 2026-11-11 21:06 UTC snapshot.

---

## 10. For Yannic

1. **Build GO for v2f now?** I recommend yes: the build runs beside v2e, costs no box time, and waiting for the probe would use up the only reserve day.
2. **If only one more H200 start can be had, it goes to v2e's extension, not to v2f.** I recommend yes.
3. **If the probe passes, v2f gets its own start and check even though it may show no gain** (R1)? I recommend yes: it is the only prefill lever left with real upside, and the test costs one start and one of three daily checks.
