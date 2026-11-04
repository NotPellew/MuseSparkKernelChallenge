# Independent final review — M0d release

**Verdict: READY-WITH-RISKS for the first unscored serving check. No concrete patch blocker found. This is not scored-submit approval or serving qualification.**

Reviewed 2026-11-04, after `date -u` (review timestamp 04:25:22 UTC). Frozen patch unchanged. No quota command, GPU execution, box action, install, commit, or child agent. Repository writes are limited to this file; CPU containers used `--pull=never`, no network and no GPU device, after MemAvailable exceeded 10 GiB.

Notation: **K** = `serving/m0_20261103/out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py`; **S** = the independently patched clean export `/tmp/m0d_final_sol.dQZ3iC/python/sglang/`; **Q** = `h200/results/m0qual_20261104T001640Z/`; **O** = `h200/results/m0qual_ops_20261104T001640Z/`. S line numbers also identify the corresponding a55ab7d5 source for unchanged files; the three changed integration files match the release overlay exactly. **MEASURED(source/CPU)** is this review's inspection/execution; **MEASURED(receipt)** is independently checked retained evidence, not a new H200 execution. **CLAIMED/inference** identifies extrapolation; UNKNOWN remains unqualified.

## Findings, ranked by severity

### R1 — MEDIUM: a passing check can qualify stock or a mixed deployment; speed cannot certify fast-path coverage

**MEASURED(source):** K:4121-4186 returns `None` on guard, self-test, build or deadline failure. Build/load failure and deadline expiration latch subsequent layers in that process to stock; already accepted layers remain fast. The hook deletes native weights only after success (S`srt/layers/quantization/muse_spark_nvfp4_moe.py:129-154`). There is no cross-rank acceptance vote. K:4156 logs expert offset, not model layer number; the same offset occurs for all 60 local MoE layers. Fast-path acceptance uses INFO, refusal WARNING, so INFO visibility also matters.

**Concrete scenario:** one rank cannot build, or some real-weight layers fail the numeric admission. All ranks can still serve using the same BF16 partial-output interface and unchanged all-reduce. A correctness/TTFT check can be green even if every layer is stock. A substantial gain could also come from only some layers/ranks being fast. `OPENING_CHECKLIST.md:47-62` correctly suspects fallback but line 59 overstates what a pass establishes about M0d/build/graph capture. Below 5% gain is a diagnostic trigger, not proof of fallback; above 5% is not proof of complete coverage.

**Consequence / handling:** keep “judge PASS” separate from “M0d coverage verified.” Count acceptance/refusal records for all eight offsets, with expected 60 fast prepares per rank (480 total), if complete logs exist. Offsets alone cannot identify individual missing layers. With absent/truncated logs, report coverage UNKNOWN; do not infer it from throughput. A new observable artifact is T3's decision if required. This is a first-check risk, not a reason to alter the frozen bytes automatically.

### R2 — MEDIUM: real-model stock agreement and mixed-rank numerics remain untested; INFO understates F8

**MEASURED(receipt):** independently extracted from Q`02_numerics/run/stage_numerics.json`: 453 candidate cases, 433 with stock comparison; worst batch/row/expert errors 0.00102600647 / 0.00287103102 / 0.00199994020 and minimum stock bit share 0.930419921875. Candidate repeatability does not eliminate this systematic numerical difference. Q`06_startup/run/stage_startup.json:732` tests candidate against itself, not a stock 60-layer model with attention, router evolution, residual gates and NCCL.

**Concrete scenario:** a reproducible MoE difference changes a target token or DFlash acceptance after amplification through real layers, failing the stock-agreement bar. A partly stock deployment changes this numerical trajectory again. Stock's observed nondeterminism is neither an exemption from the judge's bar nor a measurement of token disagreement.

**Handling:** label 220-token completion, stock agreement, acceptance effects, TTFT and throughput UNKNOWN until the judge result. A check is the appropriate next measurement. Rate F8 MEDIUM admission risk, not merely INFO. The checklist's references to stock non-repeatability must retain the measured input scope: all eight stock chains here actually were repeatable (operator report:191,202).

### R3 — MEDIUM: checklist causal diagnoses are stronger than the evidence

**MEASURED(source):** `OPENING_CHECKLIST.md:68` concludes that healthy serving plus agreement failure establishes that the kernel runs and its numeric difference caused rejection. Stock fallback and unrelated serving behavior are not excluded. Line 77 excludes MoE operation time as a 2x-TTFT cause from synthetic, single-GPU timings, although EP8 route density, graph buckets, router overlap and full prefill were not timed in the real server. Line 85 says no kernel ran before health, but startup itself executes repack/self-test CUDA kernels (K:4133-4154); graph warmup can also fail before health.

**Concrete scenario:** stock fallback plus a judge/node problem is misdiagnosed as M0d arithmetic, or a real-routing prefill slowdown is dismissed because synthetic T16384 was near parity. That can direct the next scarce check toward the wrong repair.

**Handling:** treat these as hypotheses; preserve raw result and logs, allow multiple simultaneous failures and infrastructure/aborted/cancelled/unknown-schema outcomes. Stop without retry or submit on ambiguous results. These are procedure corrections carried in this review, not patch blockers. The command forms and one-shot/no-reroll policy are sound.

### R4 — LOW-MEDIUM: cold startup/build and actual graph/routing coverage differ from the qualification

**MEASURED(source/CPU):** defaults select the qualified defines, and the local image has compiler tools and a writable default root (details below). However the packager's “default-path proof” parses the exact judge flags, then publishes a *different*, dummy-model ServerArgs (receipt script:39-52). It does not execute full real-model argument resolution or startup. The box likewise publishes a synthetic context. Real model resolution additionally enables graph-pool dedup/borrow/precarve and post-capture KV sizing (S`srt/arg_groups/muse_spark_hook.py:22-68`).

**Concrete scenario:** the judge's UID/cache/compiler limits differ, a new scale layout triggers another cold build, or an intermediate graph bucket/hot EP routing exposes a progress/performance problem absent from the synthetic sweep. A compiler failure usually leaves stock; a stuck device can exit 70; startup/OOM/graph failures can fail the run. The 1200-second build bound is not a guarantee of staying inside the check's claimed 35-minute overall deadline once model load is included.

**Handling:** preserve this as deployment UNKNOWN. Neither custom build directories nor MAX_JOBS=2 are needed for fast-path selection, but their startup behavior is not reproduced by a no-environment judge launch. No demonstrated default guard prevents the first check.

### R5 — LOW-MEDIUM: post-load repacking is defensible, but “not weight loading” is an interpretation

**MEASURED(source):** only four permitted source paths change; none is under `model_loader/`. The replacement hook acts exactly where stock converts loaded checkpoint weights into Marlin layout, with original parameters retained on refusal and removed on success (S`srt/layers/quantization/muse_spark_nvfp4_moe.py:129-160`; loader:1075-1085). It does not change checkpoint reads or expert sharding. SC6 is byte-exact conditional compression (K:3398-3415); global-scale handling follows stock (K:3815-3824; S`srt/layers/quantization/modelopt_quant.py:2685-2711`).

**Concrete scenario:** an organizer interprets “not weight loading” more broadly than the parenthesized directory exclusion and rejects custom post-load repacking. **CLAIMED/inference:** kernel integration at the stock repack hook is a strong defense, especially given `serving/RULES.md:39-48`, but this review cannot grant organizer approval. F6's risk rating is reasonable; “MET in the spirit” should be read as reasoned interpretation, not an official ruling.

### R6 — LOW: A/A offset prevents attributing a 1–2% determinism cost

**MEASURED(receipt/independent arithmetic):** raw T8 m0d_aa/m0d median is 0.972222258; T32 is 0.982957865, although both have identical code/configuration and independent banks (box driver:1823-1844). Reversing the nine-arm order does not remove the T8 offset: even/odd round medians are 0.973273752 / 0.971279767. Cause remains UNKNOWN (allocation/cache/placement/state are possibilities, not diagnoses).

**Concrete scenario:** treating m0d/m0c = 1.019885827 as a causal 1.99% determinism penalty overlooks a larger 2.78% same-code offset. Do not subtract/divide A/A to “correct” the result without a causal experiment. Large m0d/stock reductions remain strong evidence on this synthetic workload, but their exact percentage and small variant comparisons carry systematic uncertainty. The operator report:201 already states this limitation correctly.

### R7 — LOW / evidence correction: F10's allocator concern is substantially resolved in source

**MEASURED(source):** S`srt/model_executor/model_runner.py:1292` calls `get_available_gpu_memory` after loading; its default `empty_cache=True` invokes `empty_device_cache(torch.cuda)` before `mem_get_info` (S`srt/utils/common.py:432-461`). Post-capture KV resizing calls it again (S`srt/model_executor/model_runner_components/kv_pool_runtime.py:67-76`). Thus F10's “unless SGLang empties cache … UNKNOWN” has an available source answer. The retained 2.23-GiB reserved-minus-allocated difference does not establish a 2.23-GiB KV-capacity loss.

**Concrete scenario:** using the synthetic allocator ledger to predict KV capacity or to blame a later OOM leads to a wrong diagnosis. Freed whole segments can be released; fragmentation/live segments and true full-model peak memory remain UNKNOWN. F10 should be INFO, largely resolved for reclaimable cache, rather than an outstanding specific KV penalty.

## 1. Artifact identity and clean apply

**MEASURED(CPU):** reproduced clean export/apply, without using or modifying the `serving/sglang` working tree:

```bash
review_tmp=$(mktemp -d /tmp/m0d_final_sol.XXXXXX)
git -C serving/sglang archive a55ab7d5 | tar -x -C "$review_tmp"
git -C "$review_tmp" apply --check "$PWD/serving/release_m0d_20261104/patch.diff"
git -C "$review_tmp" apply "$PWD/serving/release_m0d_20261104/patch.diff"
md5sum serving/release_m0d_20261104/patch.diff "$review_tmp/python/sglang/srt/layers/moe/muse_spark_fast_moe.py"
```

Both apply commands exited 0; six NOTICE trailing-space warnings. An additional clean three-preimage export tested `git apply --check --whitespace=error` and returned128 with “6 lines add whitespace errors” (`/tmp/m0d_review_sol_strict.log`); default application remains successful. Export retained at `/tmp/m0d_final_sol.dQZ3iC`. Patch md5 **d3dc7926f67935872d8a0234ffd25c6b**, SHA256 **d14cf52b514976e647e96d956449d76e58672f77b44c67b6d792f3c3e68651a7**, module md5 **36e9d2b9711455b78be3d1de0f9525e4**. `cmp` against `out_m0d/patch_m0d.diff` succeeds. All four applied files are byte-identical to their overlay; post-image blobs are f339dd41 / bdffb836 / eb685a26 / 2cd954ac. Base resolves to **a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f**. `python3 -I serving/tools/check_patch.py serving/release_m0d_20261104/patch.diff` returns CLEAN (229966 B; four files; +4218/-0; longest addition 367).

**MEASURED(CPU/receipts):** all 442 `MD5SUMS_ALL` entries, all 19 `box/PINS.md5` entries and all 19 Q`PINS.md5` entries verify. Manifest md5 619aea4563351328769e5938fc2a6799 and box-pins md5 07fd0b7438dcab551db87ea56ed5e5ab match r13. The two review files themselves hash to e86354b5f9179f9a568a766d76351f33 (Sol) and a72cdccb96b39bef505fa216cf072afc (Kimi), matching MANIFEST.md:38. Both r13 reviews name these same module/patch/driver hashes (Sol “Reviewed pins and receipts”; Kimi section 4). O`remote_sync_verify.log:81-85` verifies all four M0d overlay files and patch on the box. Independently rehashed **69/69** files against O`remote_inventory.sha256`; no mismatch. The driver imports the pinned M0d module directly (box driver:366-375), and the prepares record DET=1 defines and fast-path acceptance. Therefore these are the reviewed bytes that ran; the H200 run did **not** launch the full patched SGLang server. Integration hooks received separate controls, not an end-to-end launch.

## 2. Judge-default path versus the box

**MEASURED(CPU):** reran the packager's default and real-class probes against this independent export, in the local image, CPU only. Logs: `/tmp/m0d_review_sol_default.log` and `/tmp/m0d_review_sol_layer.log`. The latter constructs the actual experts class at all eight EP ranks with CPU tensors reporting synthetic CUDA metadata and a sentinel builder: no GPU or compilation. All offsets **0,32,64,96,128,160,192,224** reach the builder, with no shape/EP/norm/mode refusal. These are metadata/dispatch proofs, not checkpoint execution.

| Concern | Source/receipt assessment |
|---|---|
| Master switch and Arm A | MEASURED: patched `environ.py:1771-1778` defaults fast on, main Arm A on / small Arm A off. K:3638-3661 always adds `OKC_MRND=2`, `OKC_DET=1`; chunks 4..32 use WGSDAI=0. Matches box `default` prepares for SC6, plain PRMT and LUT. No secret extra environment enables DET. |
| Serialized NVFP4 metadata and layouts | MEASURED(source): `create_weights` allocates native `[32,8192,2048]` U8 gate/up and `[32,4096,2048]` U8 down, E4M3 scales per 16 and FP32 globals (S quantization hook:99-116). Loader narrows expert dimension contiguously (S`models/muse_spark.py:1444-1462`). Retained config has group16, NVFP4 and layer exclusions (`serving/tools/tiny_muse/ref/*hf_quant_config.json:1`). These metadata copies came from a public mirror, not a fresh authenticated read of the judge's checkpoint (PROVENANCE.md:7-23). Interleaved exports are rejected by stock model construction (S model:1329-1330), not silently consumed by the fast bank. |
| Unequal gate/up global scales | MEASURED(source): K:3815-3824 deliberately uses the gate column and BF16-casts globals, matching stock ModelOpt:2685-2711 and Marlin utils:514-515. Input quantization scales are not used on stock W4A16 Marlin either. Using distinct true gate/up scales here would change stock semantics; the patch does not. |
| Weight-dependent scale layout | MEASURED(source): K:3313-3320 selects PRMT only for bytes 0x08..0x7e; K:3398-3405 selects SC6 only within its exact 6-bit interval. Other scales select plain PRMT/LUT rather than stock by themselves. Retained real-weight scan (`serving/REAL_WEIGHTS_2026-10-27.md:114-136`) found 0x44..0x7e across three full layers and positive normal breadth samples across 60 layers. CLAIMED/inference: SC6 is likely prevalent; all experts of all layers were not fully scanned. Distinct-count “top64 coverage” alone is not the SC6 guard. |
| TP8/EP8 | MEASURED(source/CPU): expert TP is 1, 32 contiguous experts per rank (S model:523-539), with native-to-local sharding as above and a checked expert map (K:3858-3873). K:3809 passes global IDs plus local offset once. No new collectives; stock `_reduce_and_unpool` all-reduces afterward (S model:751-760). Actual 8-rank execution is UNKNOWN. |
| Layers 0 and 61 | MEASURED(source + retained config): excluded from NVFP4 by the config; S model:220-226,624-645 selects BF16 experts. They never take this hook. Expected coverage is layers 1..60, not all 62 layers. |
| DFlash loading | MEASURED(source + retained metadata): draft config declares DFlash2DraftModel (`ref/RadixArk_Muse-Spark-Open-DFlash2_config.json:2-4`). Its separate dense decoder construction and loader are S`models/dflash.py:619-684,827-885,1205-1223`; no MuseSpark1xFp4Experts instances or target MoE hooks. The draft's gate_up_proj name alone does not invoke this specialized quantization method. The patch does not alter draft weights/algorithm. |
| Hierarchical cache, prefill, streams | MEASURED(source): no cache branch in the new hook. Layernorm SP defaults false (S`arg_groups/fields/parallel.py:234-244`); judge did not enable it. Ordinary router work runs on a side stream then joins before experts (S model:861-905); it does not concurrently use MoE scratch. K:3664-3677 refuses two-batch overlap, single-batch overlap and pdmux; default parsed flags are false. Hierarchical cache and chunked prefill alone do not enable those modes. End-to-end overlap/capture/cache integration is nevertheless unexecuted. |
| Graph batches | MEASURED(source): speculative request buckets <=32 are 1..8 then 10,12,...,32 (S`arg_groups/cuda_graph_hook.py:624-654`). DFlash target width is 8 (S`model_executor/runner/decode_cuda_graph_runner.py:299-334`; `speculative/spec_info.py:290-300`). Thus token T = 8,16,24,32,40,48,56,64,80,96,112,128,144,160,176,192,208,224,240,256. K:3793-3810 accepts/chunks all these; no shape table restricts them. Required nominal c=1/4/16/32 T=8/32/128/256 were soaked. Many intermediate buckets were not soaked 2000 times. Eager prefill can take arbitrary tails up to 16384; CHUNK_TOKENS=384, so 16384 is 42 full chunks plus 256. The retained prefill soak covers 383/384/385/400/768/1024/16384, not every tail or routing density. |
| `--mem-fraction-static 0.85` | Does not select/reject the kernel. MEASURED source cache clearing resolves F10's specific cached-buffer question (R7). Full target+draft+KV+graphs+hierarchical-cache peak memory and per-rank layout mix remain UNKNOWN; the single-GPU 60-bank allocation is not that peak. |
| Image/compiler/cache | MEASURED CPU image probe: local image Id/RepoDigest 8cfc5a72..., UID0, `/usr/local/cuda/bin/nvcc` CUDA13.0.88, `/opt/sglang/bin/ninja`, `/usr/bin/c++`, default `/root/.cache/torch_extensions` writable. No compilation performed. Log `/tmp/m0d_review_sol_image.log`. The box recorded image/config identifier 11244d80... (Q`batch_env.txt:11`); I did not independently equate the two digests or establish the future judge UID/mount policy. |
| Startup | MEASURED receipts: 60 prepares sum34.35s; first4.774s, later median about0.50s; cold ten-variant build125s; cold stock firstT1 call214.88s (Q build/startup JSON; operator report:175,199). These are components, not complete eight-GPU real-checkpoint startup. Per-build1200s, per-layer1500s, watchdog1800s (K:3588-3596,3748-3754). |

The CPU probes were run with `docker run --rm --pull=never --network none ... -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/sgl/python -v /tmp/m0d_final_sol.dQZ3iC:/sgl:ro -v "$PWD/serving/release_m0d_20261104/receipts/check_d:/chk:ro" lmsysorg/sglang:dev-muse-spark-open python3 -B /chk/check_d_default_path.py` (8-GiB container cap), followed by `check_d2_real_layer.py`. First probe also used read-only root/tmpfs and HOME=/tmp; the independent compiler-path probe used the image's default HOME/UID. No full server launch was attempted.

## 3. Silent fallback: conditions, probability and mixed state

**MEASURED(source):** layer refusal includes non-SM90/too many SMs; group !=16; nongated or expert TP; shape !=(32,4096,4096,8); dtype !=BF16; absent/wrong/noncontiguous/non-CUDA checkpoint tensors; invalid global scales; invalid expert block/map; wrong norm class/eps/shape or gain not exactly representable; unsupported/unreadable serving mode (K:3827-3906,4121-4131). A changed scale byte may merely select a different fast build, not force stock. Self-test/repack exceptions also return stock. Only build/load errors and `_StartupDeadline` latch all **later** layers to stock in that rank/process (K:4136-4140,4180-4184); ordinary per-layer refusal/numeric failure does not.

**Small-T detail:** K:4061-4078 requires **strictly** row error <5.2e-3 for T=1..7 and pooled 28-row error <1.0e-3 (equality fails; the prompt's <= is slightly looser than the code). K:4041-4057 also requires batch <1.2e-3 for T>=8, row <5.2e-3 and isolated expert <2.8e-3, finite output and exact no-local-route zeros. Crucially the full small-T sweep is **once per successful (device, main-defines, small-defines)**, not on every layer: K:4149-4153 caches it; subsequent layers run T16/T128 plus isolation/empty checks (K:3602-3605,4089-4115). A failed full sweep is not cached, so a later layer can retry admission on its own weights.

**MEASURED(receipt):** Q`06_startup/run/stage_startup.json:26` first layer pooled7.6e-4, worst small row1.3e-3: headroom1.32x /4x from rounded log values. Sixty synthetic layers passed, but that is one full small-T sweep for that layout, not 60 independent pooled trials. K:3582-3585 cites an older synthetic-row bootstrap tail probability about1e-4 for the pool. **CLAIMED/inference only:** if transferable, eight rank-first sweeps would have roughly0.08% chance of at least one pool refusal (union bound), per layout; this is not a measured real-checkpoint failure probability. Different checkpoint correlations, gains and rounding distributions can invalidate that estimate. Existing margins suggest healthy synthetic admission; no defensible real-weight numerical probability is available.

**Mixed output/progress:** healthy refusal keeps original tensors and runs stock; controls tested tensor identity and pristine-stock proximity (Q controls JSON; operator report:165-172). With a healthy CUDA context, mixed fast/stock ranks/layers still compute local BF16 sums over the same global IDs and call the same stock collective sequence. I find no branch-dependent missing collective or double-applied expert offset; mixed selection alone is not a demonstrated hang or wrong-model bug. It can introduce stragglers and a new numeric trajectory whose judge agreement is UNKNOWN. It is not necessarily bit-identical to all-stock.

The claim “every failure safely falls back” is too broad: K:4180 catches CUDA/OOM exceptions too; a device-side illegal access can poison the CUDA context and stock cannot repair it. A blocked startup call exits70; after native parameters are removed, forward shape/norm mismatch raises and cannot fall back (K:3780-3789). A cooperative-kernel fault or real concurrent forward can crash/hang. No such fault is established here, but fallback is a load-time selection mechanism, not runtime recovery or a guarantee that any failing kernel is harmless.

## 4. Rules and scoring

| Requirement | Assessment and evidence |
|---|---|
| Exactly220 output tokens | **UNKNOWN / NOT RUN.** Sampling/stopping untouched, but no real request completed under this patch. Source non-involvement does not prove the observable property (`serving/RULES.md:13-15`). |
| Answers match stock | **UNKNOWN / NOT RUN.** Candidate/stock numerical difference is measured; token and KL acceptance need the judge's own stock-calibrated verdict. Candidate A/A cannot supply it. |
| TTFT <=2x at every load | **UNKNOWN / NOT RUN.** MoE timing is not TTFT, and the check is claimed to exercise only c16. No c1/4/32 acceptance established. |
| Patch format/path/size | **MET by independent apply/checker.** No model_loader path, binary, rename or mode change to an existing file. New Python file mode100644 is creation. Whitespace-strict application remains F2's low deployment risk. |
| Eight routed experts | **MET in source.** Router/top-k unchanged; K:3567,3788,3832 enforces8; EP masks only nonlocal contributions. Real EP8 execution UNKNOWN. |
| 2048-token window / every key | **MET in source.** Attention and masks untouched; retained config sets2048, S model:1440-1442 returns the stock window convention. No sparse/top-k attention change. |
| Every norm | **MET in source/synthetic evidence.** Pre-expert norm still executes before new branch (patched experts:597-606); per-expert post-norm is fused with guarded class/eps/gain (K:3876-3906,3979-3987); remaining norms/reduction order outside MoE untouched. Real end-to-end acceptance UNKNOWN. |
| BF16 activations / router precision | **MET in reviewed source.** Completed expert GEMMs have stock BF16 boundaries, including stock first-rounding behavior (K:2235-2240,2264-2268,3961-3985); weighted norm/top-k result is BF16 (K:3793-3810). Router unchanged FP32 at small T; no precision relaxation. |
| FP8 KV cache / FP8 query | **MET in source.** Patch touches neither; actual Muse default selects fp8_e4m3 (S`arg_groups/overrides.py:313-321`). |
| Drafter unchanged | **MET in source.** Separate DFlash implementation/weights/loading unchanged, as traced above. No other drafting introduced. |
| Not weight loading | **No prohibited-directory edit; defensible post-load kernel-layout integration with organizer interpretation UNKNOWN.** See R5; not unconditional official approval. |
| One MoE layout per layer; portable TP/EP behavior | **MET in source.** Fast bank replaces native checkpoint layout and skips stock repack; failed layer gets stock only. No norm before the unchanged TP all-reduce, no identity-all-gather reliance, no harness-derived activation/output caching. Full TP8 runtime remains UNKNOWN. |

## 5. H200 receipt audit and limits

Independent CPU audit retained as `/tmp/m0d_review_sol_audit.py`; reproduction: `python3 -B /tmp/m0d_review_sol_audit.py` (exit0), log `/tmp/m0d_review_sol_audit.log`. It reads stage JSON and raw CSV; it never imports the GPU driver or executes a kernel. O's 69-file SHA256 inventory was independently verified as well.

**MEASURED(receipts):** Q`03_soak/run/stage_soak.json:26` contains exactly both configurations x seven T, 2000 queued each,16 inputs x3 synced: **28000 queued +672 synced**, zero mismatch/nonfinite counts, every run passing. Mixed block:546 has2000 steps, zero differences; prefill:600 has308 repeats across seven sizes, zero differences. The driver compares every observation to its input's first synced output, clones before the next replay on the same stream, and bit-checks signed zero (box driver:1450-1541,1580-1660). Success outputs were not retained as full tensors for every replay; these are authenticated detector counts plus inspected detector implementation, not independent recomputation from all observed GPU values.

**MEASURED(receipts):** startup JSON:732 has precisely T1/8/32/256 x raw/residual,60 layers,20 synced/20 queued. All60 per-layer synced/queued mismatch arrays are zero, final output identical, finite and pass; all four residual h_L extra checks are zero too. These facts support bit-repeatability of the tested synthetic chains. They do not compare against real stock text, establish a mathematical race-freedom proof or exercise NCCL. Stock soak differs at T16/32/128/256, while all eight stock chains are repeatable on their different inputs (operator report:191,202).

**MEASURED(raw arithmetic):** rederived from **52470 raw durations /5830 rounds**, not copied from operator report. Rebuilt the ±0.25s clock masks from both CSV endpoints and independently read expected1980MHz:59 dirty reads, all serving buckets1000/1000 clean; T16384 has0/30. Checked positive finite durations, each arm's absolute median, every reported paired median/p10/p90 against raw CSV (tolerance3e-6 in ratios for CSV's0.1ns rounding). All agree. Results below are *duration ratios*, lower is faster:

| T | Clean rounds | M0d/stock | M0d/M0c | M0d_aa/M0d |
|---|---:|---:|---:|---:|
| 1 | 300/300 | 0.501278 | 0.997495 | 0.995531 |
| 4 | 300/300 | 0.505421 | 1.035179 | 0.955953 |
| 8 | 1000/1000 | 0.528759 | 1.019886 | 0.972222 |
| 16 | 300/300 | 0.460790 | 1.007231 | 0.952974 |
| 32 | 1000/1000 | 0.607806 | 1.016382 | 0.982958 |
| 64 | 300/300 | 0.467001 | 1.008676 | 0.998285 |
| 128 | 1000/1000 | 0.367234 | 1.003923 | 0.994604 |
| 256 | 1000/1000 | 0.335195 | 0.998412 | 0.993605 |
| 385 | 300/300 | 0.365048 | 1.000731 | 0.998538 |
| 1024 | 300/300 | 0.714932 | 1.005207 | 0.999043 |
| 16384 | 0/30 | INVALID; all-round diagnostic0.1% slower | — | — |

Sources: Q`04_timing/run/timing_raw.csv:1`, `timing_rounds.csv:1`, stage JSON:862,931 for T8; operator report:99-156. Raw approximate medians at T8 are stock168.048us /M0c87.136us /M0d88.880us, at T32 186.144/111.360/113.152us, at T128 481.264/175.936/176.800us, at T256 657.952/220.640/220.608us. These agree with the report. A/A bias applies as R6 explains. The broad P4 INVALID logs are not erased: the reviewed driver explicitly makes correctness P4 report-only and uses per-round clock gates for timing (box driver:138-144,2089-2126). T16384 must remain diagnostic.

Q`SUMMARY.json:415` PASS follows from the requested stages' PASS/REPORT verdicts and empty problems; it means synthetic single-H200 qualification under those reviewed gates. The report's explicit limitations are appropriate. Neither summary nor operator report establishes real-checkpoint serving. Nsys checks give distinct stock/candidate kernel identities at nominal serving T; they are not an EP8 scheduler trace or TTFT measurement.

## 6. Opening checklist and F1–F10 ratings

**MEASURED(help only):** executed `okc serve help check`, `status`, `submit`, `jobs`, `diff`. Exact forms returned:

```text
okc serve check <patch.diff> [--no-wait]
okc serve status [job] [--wait] [--json]
okc serve submit <patch.diff> [--no-wait]
okc serve jobs [--json]
okc serve diff [dir]
```

Thus checklist:35,39,29 use supported serving command forms; no help advertises `--json` on check/submit and the checklist correctly gets JSON through status. No check/submit/status/jobs network action was executed. Help does not verify future response schema, stock-log availability, c16-only rung composition,35-minute deadline, duplicate accounting or daily reset semantics. The checklist labels most of those as inference; keep them provisional. `serving/RULES.md:15` verifies3 checks/1 scored daily, not the reset time; opening20:00UTC is task authorization/retained schedule, not a promise made by command help.

**Quota safety:** one explicit frozen-path check, stopped on uncertainty, no same-byte retries and separate scored approval are conservative and do not inherently waste quota. Jobs lists history, not a guaranteed authoritative remaining-quota counter; `okc problems --json` is kernel quota. Unknown/errored result or ambiguous job creation must not cause resubmission. Handle mixed pass/fail fields and infra/aborted outcomes explicitly instead of forcing one of A–E. The optional apply script (`receipts/check_a_apply.sh:6-14`) recursively deletes a fixed /tmp directory and makes a scratch git commit; for a read-only-git operator use the fresh `mktemp` export above instead. This review did not run that script.

| Finding | Rating assessment |
|---|---|
| F1 INFO | **Correct.** Noncanonical file order/functionless hunk headers are valid unified diff; clean apply reproduced. No demonstrated rejection. |
| F2 LOW | **Correct.** Six trailing spaces; default apply warns, strict-whitespace rejection is possible but unobserved. No need to modify frozen bytes speculatively. |
| F3 MEDIUM | **Correct, with qualifications in R1/section3.** Not all exceptions are safely recoverable; latch is process-local and affects later layers only; small-T full sweep is cached. Coverage cannot be certified by a speed threshold. |
| F4 LOW | **Reasonable for directory/permissions alone; combined deployment/startup coverage LOW-MEDIUM (R4).** Fresh CPU image probe confirms tools/default-root writeability locally. Actual judge execution identity and cold concurrency remain UNKNOWN. |
| F5 INFO | **Correct.** Different identifiers are not themselves proof of different image contents. Equality with box config digest was not independently proven here; retain UNKNOWN. |
| F6 LOW-MEDIUM | **Correct.** Defensible integration, organizer interpretation unresolved (R5). |
| F7 INFO | **Correct as carried evidence correction.** Sol r13 independently found actual LUT spills; Kimi r13's contrary spill-free claim is not accepted. Local final review did not recompile. PRMT/SC6 coverage of the entire real checkpoint remains extrapolated; finite-output/NaN qualification retained. |
| F8 INFO | **Under-rated: MEDIUM.** Largest unmeasured serving-admission risk (R2). Stock float nondeterminism does not answer token acceptance. |
| F9 INFO | **Correct.** BF16 boundary layers excluded by retained quant metadata and source class selection. |
| F10 INFO | **Severity acceptable; factual uncertainty overstated.** Stock empties reclaimable CUDA cache before memory accounting/resizing (R7). Actual full-model memory remains UNKNOWN, not a measured2.23-GiB KV loss. |

**Could not verify:** the judge's actual checkpoint bytes/revision or all expert scales/norms; full real-model resolved startup; the future image's filesystem/compiler/UID policy or equality of image identifiers; live8-GPU TP/EP/NCCL; every intermediate graph bucket/routing distribution; concurrent full server cache/graph behavior; real token length/agreement/KL/DFLASH acceptance; TTFT/throughput at any concurrency; judge log/result schema or quota-reset implementation. These limitations are reasons for the first check, not invented blockers. Nothing found requires replacing the frozen patch before that check; T3 should apply the result-interpretation corrections above.
