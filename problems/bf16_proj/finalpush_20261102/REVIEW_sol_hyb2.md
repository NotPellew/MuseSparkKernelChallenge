# G3 review — Sol — cand_hyb2.py

**Verdict: CLEAN (OK to check). Blockers: none found.**

Reviewed 2026-11-02 12:38 UTC. This gates an off-board check only. It does not establish H200 correctness, performance, replay safety, or submit qualification for this file.

**MEASURED identity:** target MD5 `c3e90b88cc2093a624c62ad3012c1f27`, 726,549 bytes; A MD5 `d997b0aee485658610991c730b0e0f7c`; board-file MD5 `ff4ddc0f19ab57cd4e536f549a01ca25`. All matched at intake/comparison and immediately before writing this report. Candidate line references below are to `cand_hyb2.py`.

## 1. Precision and lossless storage

**m=32:** the two compiled cases are exactly FMT 1 and FMT 0, with `MT=4, RT=1, ST=1, RED=5, DIAG=0, WR=1, WK=4, KU=8, S=4, XM=7, TG=1, CP=0` (`:12716-12717`). The MMA instruction accumulates BF16 products into FP32 (`:11952-11955`). Registers, local shared partials, remote `st.async` payloads, and the final reduction are all FP32/`float4` (`:12449-12455`, `:12507-12539`, `:12123-12127`). Output conversion occurs through `m32x_q_store` only after that sum (`:12478-12485`, `:12078`). There is no BF16 partial reduction in either active format. HILO formats and diagnostic skip-work branches are not instantiated by these cases.

The selected decoder is **DC2_DECODE=5** (`:11916`): its active reconstruction uses integer permutation, rotate, mask and addition (`:11989-12004`), not the BF16 multiply retained in other preprocessor branches. For an original 16-bit word `u`, packing preserves its low byte and sign, and encodes `e=(u>>8)&127` as either `e-base` in an eight-entry window or zero plus an escape `e XOR base` (`:11789-11810`). Reconstruction obtains the original high bits by adding the base, then XOR-patching escapes (`:11812-11826`, `:12111-12118`). The sign/code bit positions are disjoint. The stream escape entries preserve sequence, lane, register and word-half (`:11894-11911`). This is a lossless codec, not 12-bit numerical quantization.

**MEASURED CPU checks in this review:** executed only the AST-selected standalone packing helpers, without importing the candidate or initializing CUDA. All **65,536 BF16 bit patterns**, including exceptional encodings, round-tripped both through the Python unpacker and an independent emulation of the selected CUDA `prmt`/rotate/mask/add/escape path. Mixed-sign/mixed-exponent cases also passed at bases **0, 1, 60, 119 and 120**. Physically streamed data and encoded device escape entries reconstructed exactly with **0 and 32 escapes** in a warp group; **33 escapes** rejected the compressed stream. CUDA remained uninitialized. These are storage/decoder proofs, not numerical GPU execution tests.

The live plan checks the unpacked bits before accepting compressed storage (`:11850-11852`), declines escape-list overflow (`:11903-11905`), and tries plain BF16 FMT 0 if FMT 1 is declined (`:13164-13170`). Before either plan can be returned it additionally checks **every weight column** with one-hot inputs and tests random/spike inputs (`:12731-12765`). If neither plan passes, m=32 remains on A. CPU stand-ins exercised both transitions.

**m=128:** config 0 uses the original BF16 weights: `G=36` divides 2304, so `qbig_pack` returns `w.contiguous()` without changing precision (`:13071-13081`). Generated WGMMA instructions have FP32 accumulators (`:12794-12797`). RED 5 sends FP32 `float4` values, sums all three ranks in FP32, then performs the final BF16 conversion for the shared-memory transpose/output store (`:12951-12987`). The BF16 staging there contains completed GEMM outputs. No subsequent arithmetic reduces those BF16 values.

## 2. Independent provenance and attribution comparison

**MEASURED:** fetched the pinned [upstream submission](https://raw.githubusercontent.com/NathenFernandes/muse-bf16-proj/86aff75e6aca72511bf9b41b6dc190bf1e763373/submission.py), without importing or executing it. Its **633,375 bytes** equal the board file's decoded `_HYB_V18_B64` byte-for-byte; SHA256 is `111630ff363e5988ca57f28434a2e1a7e9c1d524079c64727b52c6aa287dcb44`.

Independently indexed upstream top-level definitions and compared every extracted definition/assignment. All **31 statements** match: **29 source-text matches**, and **two exact decoded CUDA-string matches**, as disclosed at `:11749-11752`. Their decoded SHA256 values are:

- m32 CUDA: `96029713448db78c52b8e1d8f80b5338415e1bace9f752918cb9cba650d7603b`.
- qkvbig CUDA: `8d4272dde4eaba0e8b91647bf066f10048e063d93589cbdad4b81f07cc1a068d`.

The three support imports are visible at `:11759-11761`. Config pruning is explicitly outside the extract (`:13149-13151`); the kernel body remains unchanged. No added executable code uses base64, zlib, exec or eval. The repository, file, full commit, author, extraction/change description and full MIT notice are present, consistent with the pinned [upstream license](https://raw.githubusercontent.com/NathenFernandes/muse-bf16-proj/86aff75e6aca72511bf9b41b6dc190bf1e763373/LICENSE). A's existing attribution is retained.

The statement body after the support imports equals `v18_qkv_extract_plain.py` and hashes to the advertised `bdd281d06fb31fbfd7c31e569526d23d86f5e0a978e6c7c41b4bf8c71ed3b432`. Minor documentation issue: `:11754` calls this the entire text between the markers, but including the support comment/imports produces `1c347682a75d2936a0b092bfcfeff38270c1b7bb09172f2a2002b1c660db1f22`. The actual source comparison passes; this hash-label imprecision is not a blocker.

## 3. Rules, portability and preservation of A

**MEASURED diff:** exactly two insertions: **24 attribution lines** after the first line and **1,590 appended lines** after A's end. No existing line is removed or replaced. The added module-level bindings overlap A only at the intended `prepare` and `kernel_fn` replacements; imported helpers do not overwrite A's globals. This preserves the original-to-p3 fixes documented in `pubbase_20261102/keell/REVIEW_sol_p3.md`.

The wrapper captures A's final prepare/runtime functions (`:13226-13227`) and delegates every other cell to A (`:13303-13314`). The only adopted runners are qkv_gate m=32 and m=128. Dispatch checks shape, layer, dtype, CUDA residency, contiguity and alignment; it does not examine activation values. The existing context bind precedes a hybrid launch. Each call reads its supplied activation pointer and recomputes the output; the qkvbig TMA descriptors are encoded from the current pointer at launch (`:13049`). No activation-derived output/state cache is retained.

The extra FP64 reference checks and paired timings run only during prepare on independently generated synthetic inputs (`:13174-13223`, `:13268-13300`). Adoption requires numerical acceptance followed by strict `th < 0.97 * tb` (`:13292-13298`). This is internal kernel selection, with no alteration of judge timing, reference modules, input generation or benchmark machinery. Runtime runners contain no host synchronization or tensor-value reads. Their ordinary `torch.empty` outputs use CUDA graph allocation/capture behavior; no separate runtime workspace allocation or preprocessing worker is introduced.

The m32 clock-dependent scheduling point cannot take its trap branch for admitted m<=32 (`:12013-12016`). Its separate globaltimer check is a barrier-failure watchdog (`:12063-12068`). qkvbig profiling is disabled. These do not select cheaper math based on benchmark phase or timing.

Both added paths compute the standalone column-parallel qkv projection from current BF16 activations and losslessly stored BF16 weights. They introduce no norm, all-reduce/all-gather shortcut, MoE layout, first-layer singleton or router change. The FP32 small-token router and completed-GEMM BF16 boundary remain as in A.

**MEASURED CPU control-flow checks:** **307 dispatch cases** covered all four adoption combinations, the five layers, scored/nearby/test token counts, unsupported dtype/layout/alignment/residency, and a runner returning None. Separate stand-ins checked compressed-plan decline to FMT 0, failed verification to no plan, successful prepare adoption, non-H200 skip, and exception handling clearing the hybrid routes. No GPU was used. A's algorithms can still vary between runs because its inherited prepare autotunes; exact source/dispatch preservation is not a promise of identical tuning outcomes under concurrent compiler load.

## 4. Prepare and whole-run estimate

Only **two additional extension sources** are requested, sequentially in one background thread, overlapping A's preparation (`:13237-13251`). After successful background builds, subsequent calls use the same sources/cache keys; a failed background build can be attempted again by the synchronous prepare path. The m32 verification launches at most **256 one-hot batches per tried format**, plus five random cases; then there are two fixed numerical/timing screens. Each screen uses **27 replay pairs**, including warm-up pairs, rather than an unbounded search.

**CLAIMED estimate:** approximately **140-210 s preparation**, based on the builder's approximately 130 s A estimate plus up to roughly 60 s for the two full builds and roughly 10 s for packing/verification/screens, with overlap normally reducing the increment. Supporting retained evidence: A's judge log records its core prepare at **55 s** and V6 tuning at **24.9 s**; the board's full v18 preparation records **54 s and 66 s** (`dev/r13_hybrid/profiles/cand_r13_hybrid_frozen.9217ec59230544c6.log:50` and `.3e6185f471614511.log:50`). Those are other runs, read here, not reproduced timings or an upper bound for these pruned builds.

The added timing has **108 flush/replay pairs in total** across the two screens, with each flush reading 256 MiB; its GPU traffic is modest relative to compilation. This does not suggest a likely violation of prepare's **300 s** or the whole run's **600 s** limit (`TASK.md:20`, `:120`). However, the background `join` and builds have **no hard timeout**, and the available A profile does not establish whole-run wall time. The builder's estimated ceiling is not an enforced ceiling. Actual `HQ|DONE` duration and judge completion remain UNKNOWN for this MD5.

## 5. Async check gate

For m32, barrier initialization/arrival, initialization publication and cluster rendezvous precede remote pushes (`:12173-12187`, `:12507`). The selected geometry expects **6,144 remote bytes per receiving CTA**. Independent CPU enumeration of actual sender/rank/warp/token ownership reproduces that count exactly. Each receiver also synchronizes its local stores before its acquire wait and FP32 sum (`:12537-12539`). CP=0 and XM=7 remove the dormant cp.async/shared-activation-ring paths from these instances.

For qkvbig, the selected shape has LR=NR=64 and KT=1. Every TMA load expects **24,576 bytes**; the producer/consumer ring uses stage parity and four consumer-warp arrivals before reuse (`:12854-12929`). PIPE=539 permits two pending WGMMA groups, while ST=8 keeps the reused slot behind completed groups. A final `wgmma.wait_group 0` precedes accumulator export (`:12932`). Cluster receive initialization/publication and rendezvous precede `q_push`; the receiver acquire-waits before reading incoming partials. Independent CPU enumeration matches the expected **24,576 / 20,480 / 20,480 incoming bytes** for ranks 0/1/2 and confirms **complete, disjoint final output ownership** for all 128x64 entries of each weight-row group.

These checks found no missing transaction, obvious unsafe slot reuse, skipped reduction or probable synced-run hang. `st.async` completion and WGMMA waiting were assessed against the relevant [PTX instruction semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html). This is source/count analysis, not a formal proof of all scheduling or cluster-lifetime behavior.

## Residual risks

- The exact candidate has not executed on H200 in this review. The pruned qkvbig build has a different extension binary from the full board module; device-only preflight does not qualify host linking or runtime behavior.
- Queued-replay races and cluster/barrier lifetime behavior remain unqualified. The required **2,000 queued graph replays per scored shape compared with synced runs** remain a pre-submit gate, not a reason to block this check.
- Prepare/whole-run wall time is estimated, not bounded; compiler contention and the unconditional background join can stretch it.
- Prepare timing is noisy, and concurrent builds can affect A's own tuning. Either cell may remain on A; this review establishes no score gain.
- Ordinary numerical rejection is per cell, but a thrown adoption exception clears **both** hybrid routes (`:13256-13258`). A sticky CUDA fault or hung kernel cannot be made safe by that Python fallback.
- The extract hash comment excludes the visible support imports despite its wording; use the verified statement-body boundary or the full-marker hash above for independent reproduction.

## Scope and retained validation

Read the full G3 brief, root TASK/reference/checks, AGENTS rules, builder notes/generators/test/preflight, imported CUDA and live wrappers, A preservation delta and inherited p3 review, and pinned upstream source/license. Independently regenerated the two build-source strings with a CPU recording stub: names/byte counts match the retained preflight, including `qbig_a440f315328c1026` (15,783 bytes). The builder's `preflight_hyb2.log:1-17` reports successful compilation of the three recorded device TUs, but overall **FAIL** for its TASK-location check; that FAIL is not relabeled PASS here.

Only this report was written. No candidate import, GPU execution, compiler launch, okc, Git, box operation, install or child agent was used. Actual compiler counts for this review: **zero nvcc, zero host compiler**. Source bytes, CPU packing/control-flow/count results and the report support this CLEAN pre-check verdict; hardware and timing claims remain separately scoped.
