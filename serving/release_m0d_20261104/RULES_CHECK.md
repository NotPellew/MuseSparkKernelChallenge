# M0d release: rules check (serving/RULES.md "Patch rules" + scoring requirements)

Written 2026-11-04 04:14 UTC (after `date -u`) by the packaging sub-agent. Local, CPU-only; no `okc` command that spends quota,
no box, no GPU. Labels: **MEASURED** (a receipt in this directory or a repo file at the stated path/line) and **CLAIMED**
(the stated basis, not re-measured by this packaging task). Status: **MET**, **NOT RUN** (needs the real 8-GPU run or the
judge), **UNKNOWN** (cannot be decided from the evidence in hand).

Paths: `K` = `serving/m0_20261103/out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py` (md5 36e9d2b9).
Line numbers for the three hook files are in the **patched** tree (frozen patch applied to a55ab7d5; `receipts/check_a_apply.log`).
`RECEIPTS` = `serving/release_m0d_20261104/receipts/`. `QUAL` = `h200/results/m0qual_20261104T001640Z/` (single H200, synthetic weights).

Frozen artefact: `patch.diff` md5 `d3dc7926f67935872d8a0234ffd25c6b` (229,966 B), identical to
`serving/m0_20261103/out_m0d/patch_m0d.diff` (`cmp` identical, `receipts/check_a_apply.log`).

## 1. Patch rules (`serving/RULES.md:50-59`)

| # | Rule | Status | Evidence |
|---|---|---|---|
| P1 | A unified diff (git diff) against base a55ab7d5, changing only files under `python/sglang/` | **MET** | MEASURED `RECEIPTS/check_a_apply.log`: `git apply --check` rc 0 on a clean `git archive a55ab7d5` export; exactly 4 files change, `git status --porcelain` shows no path outside `python/sglang/`; the three modified files' pre-image blob ids in the patch (`e6cf0dd`, `97b1474`, `f6d450a`) equal `git rev-parse a55ab7d5:<path>` (`RECEIPTS/check_a_blobs.log`); post-image blobs (`f339dd4`, `bdffb83`, `eb685a2`, `2cd954a`) equal `git hash-object` of the overlay files (`RECEIPTS/check_b_format.log`). Also MEASURED `check_patch.py` CLEAN (`RECEIPTS/check_c_rules.log`). |
| P2 | Not weight loading (`python/sglang/srt/model_loader/`) | **MET in the letter; MET in the spirit with one interpretive risk** | Letter: MEASURED, no path under `python/sglang/srt/model_loader/` in the diff (`check_a_apply.log`, `check_c_rules.log` `paths`). Spirit: section 3 below. |
| P3 | Only source files (.py .cu .cuh .h .hpp .c .cc .cpp .json); no renames, mode changes or binary patches | **MET** | MEASURED `check_c_rules.log`: 4 files, all `.py`; 0 renames, 0 binary hunks; the only mode line is `new file mode 100644` on the one created file (a creation, not a mode change; `grep` of the diff headers in `RECEIPTS/check_b_format.log`: no `old mode`/`new mode`/`similarity`/`rename`/`GIT binary`). 0 NUL bytes, 0 CR, 0 non-ASCII bytes (`check_c_rules.log`). |
| P4 | No added line over 400 characters; at most 720 KB | **MET** | MEASURED `check_c_rules.log`: longest added line 367 bytes = 367 chars (no non-ASCII), 4,218 added / 0 removed lines; 229,966 B = 31.2 % of 737,280 B. `--selftest` PASS 13/13. |
| P5a | The model stays the model: **8 routed experts per token** | **MET (source) / NOT RUN (real model)** | Source: `K:3567` `_TOP_K = 8`; `K:3788-3789` raises unless `topk_ids.shape[-1] == 8`; `K:3830-3833` (`_check_shapes`) refuses a layer whose `top_k != 8`. The routing itself (router, top-k selection, `topk_ids` / `topk_scores`) is untouched stock code: the diff only adds the call at `muse_spark_fp4_moe.py:599-606`. MEASURED single H200: 453/453 numerics cases routed top-8 over the 32 local experts (`QUAL/OPERATOR_REPORT.md`). Real 8-GPU EP8 routing: NOT RUN. |
| P5b | The model stays the model: **the 2,048-token window** | **MET (by non-involvement)** | The patch has no attention, KV-cache, sliding-window or mask code: the 3 hook hunks touch only the MoE experts class, the Marlin-prep method and `environ.py` (patch lines 1-79); the 4th file is the MoE module. Stock attention (FA3, `sliding_window` 2048) is not called differently. MEASURED (diff headers, `check_a_apply.log`). |
| P5c | The model stays the model: **every norm** | **MET (source + synthetic numerics) / NOT RUN (real weights)** | Pre-expert norm: still run by stock before the fast path (`muse_spark_fp4_moe.py:598` `hidden_states = pre_expert_norm(hidden_states)`, then the new branch at `:599`). Post-expert norm: folded into the kernel (the weight-first RMSNorm of stock's `MuseSpark1xRMSNormWithInputScale`, eps 1e-8, FP32 sum) and guarded: `K:3876-3891` (`_check_norm`: class, eps == 1e-8, `[4096]` effective weight) and `K:3899-3907` (`_kernel_norm_weight`: requires `1 + bf16(eff-1) == eff` exactly, else the layer stays stock). `FastMoe.forward` raises if the norm object differs from the one bound at load (`K:3784-3785`). MEASURED CPU: the exactness guard accepted every tested bf16 gain, including `eff` down to 0.03 (`RECEIPTS/check_d/run3.out`), so it should not fire on real weights; real post-expert-norm weights have NOT been run through it. All other norms (input, attention, pre-expert, final, router) are untouched stock code. MEASURED numerics vs stock Marlin + norm: 453/453 pass, worst batch rel L2 1.0260e-3 (bound 1.5e-3) (`QUAL/OPERATOR_REPORT.md`). |
| P6a | Nothing below stock's precision: activations stay BF16 wherever stock keeps BF16 | **MET (source + synthetic numerics; reviewed) / NOT RUN (real weights)** | M0d reproduces stock's BF16 boundaries rather than relaxing them: completed GEMM1 output rounded (stock Marlin's first rounding, `OKC_MRND=2`, `K:2235-2240`, `K:2264-2268`) before SiLU, completed GEMM2 output rounded before the norm gain; norm sum and top-k sum in FP32; output BF16 `[T,4096]` (`K:3793-3812`). Hook inputs/outputs are BF16 (`K:3786-3787` raises otherwise). Reviews: `serving/m0_20261103/REVIEW_RS_sol_r13.md` and `REVIEW_RK_kimi_r13.md` (both CLEAN-WITH-RISKS, no precision finding) (CLAIMED: reviewers' source reading). MEASURED vs stock Marlin: worst batch 1.0260e-3, worst row 2.871e-3, worst expert 1.99994e-3, lowest bit-identical share 0.930420 (`QUAL/OPERATOR_REPORT.md`). Stock's router stays FP32 at T <= 8 (untouched). |
| P6b | The FP8 KV cache stays FP8; stock's FP8 query in FA3 attention stays | **MET (by non-involvement)** | Nothing in the diff touches attention, KV cache, `--kv-cache-dtype` or any query path (see P5b). |
| P7 | The drafter is DFlash with its released weights, unchanged | **MET (by non-involvement)** | No file under `speculative/`, `models/dflash.py` or any drafter path is in the diff; the launch flags (draft model, `--speculative-num-draft-tokens 8`) are unchanged. MEASURED (diff file list). The drafter model has no `MuseSpark1xFp4Experts` (CLAIMED: DFlash2 is a separate architecture, `serving/tools/tiny_muse/PROVENANCE.md` section 3); if it did, `_check_shapes` would still refuse a mismatching layer. |
| P8 | Other drafting only from the requests themselves | **MET (n/a)** | No drafting change. |

## 2. Scoring requirements (`serving/RULES.md:11-15`, `dev/kb/serving.md` section 2)

| # | Requirement | Status | Evidence |
|---|---|---|---|
| S1 | Every request returns exactly 220 tokens | **NOT RUN** | The patch does not touch sampling, stopping or token budgeting, so a length change would have to come from a crash, a hang or garbage output. First evidence: `okc serve check` (c = 16 only). The 8-GPU helper `box/full_depth_8gpu.sh` has not been run. |
| S2 | Answers match stock's, "nearly as well as stock agrees with itself" | **NOT RUN / UNKNOWN (the largest open risk)** | M0d is not bit-identical to stock Marlin: MEASURED worst batch rel L2 1.0260e-3, row 2.871e-3, expert 1.99994e-3, lowest bit-identical share 0.930420 (`QUAL/OPERATOR_REPORT.md`; bounds 1.5e-3 / 7.5e-3 / 4e-3, floor 0.90). M0d is bit-repeatable (MEASURED: 28,000 queued + 672 synced + 2,000 mixed + 308 prefill soak and 8 sixty-layer chains, 0 differing elements); stock itself is not bit-repeatable at T >= 16 (MEASURED, same report) so exact-bit parity is impossible even for stock, but token-level agreement through 60 layers of real weights, TP8 all-reduces and DFLASH verification is UNKNOWN. A systematic candidate-vs-stock numeric gap is not removed by repeatability (Kimi r13 residual risk 2). Not exercised on real weights at all. |
| S3 | TTFT at most 2x stock's at each load | **NOT RUN** | Proxy only: MEASURED MoE-op CUDA-graph replay, m0d/stock median: T1 0.501, T4 0.505, T8 0.529, T16 0.461, T32 0.608, T64 0.467, T128 0.367, T256 0.335, T385 0.365, T1024 0.715 (clean clocks VALID); T16384: 0 of 30 clean rounds, all-round ratio 1.0007 (diagnostic only) (`QUAL/OPERATOR_REPORT.md`). That is op time, not TTFT; startup is not TTFT. Per-chunk host work: one comparison per 384-token chunk (`K:3793-3812`). |
| S4 | The judge's flags are unchanged | **MET** | The diff touches no argument parser, `server_args.py` or flag default; the fast path is on by default through `envs.SGLANG_ENABLE_MUSE_SPARK_FAST_MOE = EnvBool(True)` (patched `environ.py:1771`) with NO environment variable and the flags of `serving/RULES.md:22-29`. MEASURED CPU in the judge image with those flags parsed and published: `RECEIPTS/check_d/run1.out` (section D of `OPENING_CHECKLIST.md` summarises). |
| S5 | No weight-loading changes | **MET (letter) / see section 3 (spirit)** | As P2. |
| S6 | 8 routed experts per token | **MET (source)** | As P5a. |
| S7 | The 2,048-token window | **MET** | As P5b. |
| S8 | Every norm | **MET (source)** | As P5c. |
| S9 | BF16 activations | **MET (source)** | As P6a. |
| S10 | FP8 KV cache | **MET** | As P6b. |
| S11 | Drafter unchanged | **MET** | As P7. |

## 3. The hook on `_process_weights_for_marlin`, against "not weight loading (python/sglang/srt/model_loader/)"

What the patch does (MEASURED, patched `layers/quantization/muse_spark_nvfp4_moe.py:129-142`; patch lines 48-79):
`MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin(layer)` first calls `muse_spark_fast_moe.prepare_layer(layer, group_size=...)`.
That repacks the layer's already-loaded checkpoint tensors (`gate_up_proj`, `down_proj`, their block scales and global scales) into one
WGS bank and returns a `FastMoe`; on success the method sets `layer.fast_moe`, deletes the six checkpoint-layout parameters
(`del layer._parameters[native]`) and returns without running the stock Marlin repack. On any refusal it returns `None` before anything is freed
and the stock Marlin repack runs on the untouched tensors (`K:4121-4186`).

**In the letter: MET.** The rule's own parenthetical names the directory. No file under `python/sglang/srt/model_loader/` is in the diff
(`check_a_apply.log`, `check_c_rules.log`), and the loader code that calls `process_weights_after_loading`
(`model_loader/loader.py`, e.g. `postprocess_weights`, `loader.py:1075-1087`) is not modified. `models/muse_spark.py` `load_weights` / `_copy_expert_stack`, which read
the checkpoint into parameters, are also untouched.

**In the spirit: MET, with a residual interpretive risk.**
- *What is not changed:* which checkpoint is read, how its tensors are read and mapped, the quantisation, the dtype, any weight value. The bank is built from the same NVFP4 codes and
  FP8 block scales and the same global scales as stock reads (global scales collapsed to the gate column exactly as stock's Marlin branch does, `K:3815-3824`). The 6-bit scale encoding (SC6) is used only when
  every scale byte of the local experts passes an exact check (`K:3398`, `_sc6_ok`); it is lossless and falls back to plain / LUT scale decoding otherwise (`QUAL` exercised SC6, plain-PRMT and LUT builds).
  The startup self-test compares the kernel with an FP64 oracle built from the layer's own checkpoint tensors before the layer is accepted.
- *What is changed:* the **post-load layout transform** for the routed experts: Marlin's tile layout is replaced by the WGS kernel's layout, in the one method that already performs that
  transform for stock (`_process_weights_for_marlin`, called after loading). That is a kernel-integration step. `serving/RULES.md:40-48` lists the Marlin MoE runner and the routed experts as the biggest lever and says "Faster kernels from the kernel problems plug in at the same places";
  the MoE kernel problem's own rule allows exactly this ("Repack them in `prepare()`, and compress them losslessly if you like, but don't store them at a different precision", `problems/moe_w4a16/TASK.md:76`).
  Precision is not lowered (NVFP4 stays NVFP4; lossless SC6).
- *Memory:* one MoE layout per layer (no second copy). MEASURED: 60 banks = 49.219 GiB, scratch 0.1534 GiB, per bank about 0.82 GiB vs about 0.84 GiB of checkpoint NVFP4 data (`QUAL/OPERATOR_REPORT.md`; the bank is smaller only through lossless SC6).
- *Residual risk (LOW-MEDIUM, unresolvable without changing bytes):* a reviewer who reads "weight loading" to include everything that happens to weights between the checkpoint and the first forward could object to a custom post-load repack.
  There is no official Q&A channel (AGENTS.md). Mitigations that already exist: the diff is outside `model_loader/`; the repack is from the loaded bytes, lossless and self-tested; and stock itself does a repack at this point. No code change is recommended or possible here (frozen).

## 4. Team portability rules (AGENTS.md "Portability (HARD)")

| Rule | Status | Evidence |
|---|---|---|
| Does it carry over to real SGLang serving (TP8/EP8, 60 NVFP4 layers)? | **MET by construction; real-run NOT RUN** | The patch IS an SGLang patch (hooks in the real classes). MEASURED CPU: the real `MuseSpark1xFp4Experts` constructed at tp8/ep8 for all 8 EP ranks reaches the extension-build step with no guard firing (`RECEIPTS/check_d/run2.out`). Layers 0 and 61 are BF16 experts (`hf_quant_config.json` excludes `layers.0.` and `layers.61.`, `serving/tools/tiny_muse/PROVENANCE.md` section 2) and keep stock code; the fast path covers layers 1-60. |
| Router FP32 at T <= 8; no norm sums before a TP all-reduce; no identity-all-gather reliance; BF16 boundaries kept | **MET (n/a or by construction)** | The patch is MoE-experts-only: the router, the pooler / unpooler and `_reduce_and_unpool` with its real all-reduce (`models/muse_spark.py`) are untouched. The post-expert norm is per route, before the top-k sum, as in stock (the kernel returns this rank's partial; the all-reduce is stock's). |
| One MoE weight layout per layer | **MET** | `K:3552` ("One WGS bank per layer (B3)"); `_copy_gib` counts distinct device bytes; MEASURED `QUAL` startup banks 49.219 GiB for 60 layers. |

## 5. Licence and attribution (summary; full receipt in `RECEIPTS/check_f_licence.log`)

MET. `K:7` states "Apache-2.0; modified by team NotPellew. Full upstream NOTICE retained below"; `K:29-61` hold the full upstream NOTICE, line-for-line identical to
`problems/decode_layer/pubbase_20261102/keell/UPSTREAM_NOTICE` (md5 96e8655d754f5e3fcd46cadb04ee0c96) after removing the comment prefix (MEASURED,
`check_f_licence.log`). That meets the bar Kimi set in `problems/decode_layer/pubbase_20261102/keell/REVIEW2_kimi_p3sow8.md` B1 (the NOTICE text, including the keell0renz copyright, the
third-party entries and the MIT permission text, must be readable inside the submitted artefact itself). The full Apache-2.0 text is not embedded in the module, but the patched tree is SGLang's, which carries the same Apache-2.0 `LICENSE`
at its root (substantively identical to `UPSTREAM_LICENSE`; only the appendix copyright line differs), and a patch cannot add files outside `python/sglang/`.

## 6. Summary

- Every patch rule: MET (P2 in the letter and, with one stated interpretive risk, in the spirit).
- Not decidable locally: S1 (220 tokens), S2 (answers match stock; the largest unknown), S3 (TTFT) are NOT RUN; they need `okc serve check` (c = 16) and the scored run.
- No blocker found. Findings (all non-blocking) are in `MANIFEST.md`.
