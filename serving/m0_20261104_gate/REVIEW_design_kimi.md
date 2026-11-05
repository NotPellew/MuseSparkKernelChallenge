# Independent review: replacement M0d startup self-test

Review written 2026-11-05T20:21:41Z (MEASURED: `date -u`). Reviewer: Kimi, independently of the other vendor's review. I did not read `REVIEW_design_sol.md`.

# VERDICT: BUILD AFTER THESE CHANGES

The L59.r2 analysis is strong evidence for a rounding near-tie shared by M0d and stock, and the two block statistics are promising admission checks. The proposal is not yet a sound implementation or release plan. Its largest problems are unmeasured shipping-path coverage, shared kernel/oracle semantics, weak false-fallback statistics, and several exact checks that do not prove what their table claims.

## Required changes, ranked

1. **P0, before the re-probe: close the arithmetic coverage holes.** The iso1024 gate measures only 32-row expert jobs, i.e. the `WGSMMA<4>` specialization. Add a predeclared coverage matrix for every shipping WGMMA width, both Arm A states, mixed expert counts, chunk tails, and the real graph buckets, or explicitly limit the design's claims and obtain equivalent independent real-weight coverage elsewhere. Add an independent known-answer test for the real global-scale and rounding semantics; the current kernel and oracle share those semantics and cannot check them themselves.
2. **P0, before the re-probe: make calibration and validation path-specific and genuinely held out.** Keep the large-build bounds fixed, derive the small-build bounds in a separately sealed Part A before any Part B data are visible, and do not transfer either bound to another job width or routing regime without calibration. Predeclare a meaningful false-fallback budget and sample size. The proposed 20 clean pairs are a useful smoke test only; they cannot support a deployment-rate or speed-retention claim.
3. **P0, before any release: do not call the accepted single-row blind spot harmless.** The measurements prove non-separation from one FP64 oracle, not token-level safety. Either add a full-depth, eight-rank boundary-defect agreement test against stock A/A, or document this as an unquantified residual correctness risk and do not claim coverage. The agreement probe of the unmodified kernel does not answer the effect of an additional planted defect.
4. **P0, before the re-probe: correct the exact checks.** Narrow X1 to what inverse repack actually proves; add a runtime-decode known-answer test offline. Require `moe_ep_size == 8` and a valid rank in X2. Specify X3's edge cases and zero/nonzero meaning. Pin a qualified library or stop treating X5 as a build identity check, and check identity across ranks. Take X6's final bank hash and guard readings after every custom kernel call. Fail closed on every nonfinite output/reference/statistic. Specify X8 across call sequences, not only two immediately repeated calls.
5. **P0, before a third H200 start: create a new sealed run packet.** This needs the implemented module, CPU fixtures, new scripts and mechanical summary, a new pre-registration with verdicts fixed before data, new pins, and independent reviews of both module and harness. Old seals must remain untouched. Include the required warm-up, fresh result directory, hard path checks for both builds, cleanup/fuse receipts, and the agreement-probe precondition. Any added coverage requires a revised sealed time budget.
6. **P1, before asking SGLang maintainers to review it: simplify the patch.** Move library reproducibility, guard/race campaigns, width sweeps, and long determinism soaks offline. Keep a small startup set: independent inverse repack, exact EP/norm invariants, no-local-routes zero, and the narrow arithmetic gate. Publish an actual added/removed line budget and fault-injection matrix; do not grow all eight checks merely because each has some value.

---

## 1. L59.r2 reproduction and conclusion

### 1.1 Directly reproduced from retained primary records

I used a standard-library Python recomputation (`python -I /tmp/m0d-kimi-review.9ag2zC/reproduce.py`) over the retained item JSON, row CSVs, and block CSVs, not the prose in `L59R2_ANALYSIS.md`.

**The retained BF16 row** (MEASURED: `h200/results/gate_20261104T190317Z/raw_results/03_measure/run/items/L59.r2.json`, `failing_dumps[0]`; independently recomputed):

| quantity | result |
|---|---:|
| oracle row norm / dominant channel / dominant energy share | 8.8430076288 / 401 / 0.1162932936 |
| oracle / M0d / stock at channel 401 | -3.015625 / -2.984375 / -2.984375 |
| M0d-stock bit-equal elements | 4,092 / 4,096 |
| differing M0d-stock channels | 509, 1090, 1835, 2185 |
| M0d relative L2 / dominant part / other part | 0.004225351556 / 0.003533865548 / 0.002316331164 |
| M0d signed dominant move | 2 steps toward zero |
| other significant differing / away / toward | 674 / 652 / 22 |
| mean relative shift of those other elements | +0.0009294792 |
| norm-compensation prediction | +0.0012010280 |
| M0d excess / signed bias, recomputed with the sealed definitions | 0.001783795276 / +0.1657068063 |
| stock relative L2 / excess / signed bias | 0.004225464293 / 0.001783848671 / +0.1664921466 |
| one-step dominant floor | 0.001766932774 |

These values reproduce the document's row decomposition, including the quadrature sum giving approximately 4.225e-3 and the shared two-step dominant disagreement (MEASURED: same command and source).

**The clean noise tables** (MEASURED: all retained `*_rows.csv.gz` and `*_blocks.csv`; independently recomputed):

- There are 103,068 arm-row records and 4,032 arm-block records; 1,344 iso1024 block records comprise 672 per arm.
- Maximum row excess is 0.00178385 at L59.r2 iso32 row 17 in stock; M0d has 0.00178380 there. Maximum row |bias| is 1.34741 at L31.r3 iso1024 row 803 in both arms. Maximum row `ulpmax` is 49 at L1.r3 T5 row 1 in both arms.
- M0d has 294 rows with `ulpmax > 10`, stock 154, and 141 rows exceed 10 in both; 283 of M0d's 294 are mixed-T rows. The claimed shape of the tail therefore reproduces, though its mechanism is not independently traced.
- Worst iso1024 clean |bias| is 0.0364292 at L31.r3 block 25 in M0d. Worst clean excess is 0.000300228 on that same block. Maximum block `ulpmax` is 6 in both arms.
- At L31.r3, row 803 has 2,818 significant elements and bias -1.34741; its block has 98,712 significant elements and bias -0.0364292. Diluting the row gives -0.03846545. The remaining rows contribute +0.00209609 average bias, bringing the block to the measured value. This strongly supports the claimed one-row common-mode event (MEASURED: independently recomputed from L31.r3 row/block CSVs).

**The candidate statistics and bounds** (MEASURED: all raw item JSON `defects` arrays and iso1024 CSVs; independently recomputed):

| statistic | worst clean N | weakest required defect D | D/N | sqrt(N*D) | bound/N | D/bound |
|---|---:|---:|---:|---:|---:|---:|
| block |bias| | 0.0364292 | Q-expert 0.4643672693 | 12.74711685 | 0.1300635542 | 3.57031047 | 3.57031047 |
| block excess | 0.000300228 | K-scale16 0.0242875849 | 80.89713436 | 0.002700335725 | 8.99428343 | 8.99428343 |

Q-expert has weakest excess 6.7056767e-5 and K-expert/K-expert-neg weakest |bias| 0.6916403547/0.6771011495, so bias is necessary for those fixtures. K-scale16 has weakest excess 0.0242875849, so excess is necessary for that fixture (MEASURED: same raw records and command).

### 1.2 What reproduces only as arithmetic over retained derived JSON, not as a fresh GEMM

From `l59r2/h_tie.json`, `trace_l59r2.json`, and `trace_fp32.json`, I recomputed the following identities (MEASURED for the arithmetic, but the accumulators themselves are retained derived evidence, not independently regenerated measurements):

- GEMM1 distance = 0.0001239776611 of a BF16 step; cancellation ratio = 101.0619766; `2^-24 * sum_abs_terms` = 0.0985006239; distance/scale = 0.0805535031.
- The FP32-side accumulators are -16351.994140625 (sequential RN), -16351.998046875 (k16 RN), -16351.931640625 (k16 RZ), and -16352.01171875 (CPU BLAS). Thus the document's early statement that *every* FP32 model crosses is too broad: its own CPU-BLAS model does not. The later section correctly acknowledges that exception.
- The GEMM2 midpoint gap is 0.02244475484 and the a[1535] lever is 0.029296875. The retained y-step and output-step fractions are 0.0077519380 and 0.0051813472.
- Sequential and k16 RN models match M0d on 4,092 elements and stock on 4,094; k16 RZ matches M0d on 4,094 and stock on 4,093. CPU BLAS matches only 3,325/3,323. FP32 in GEMM1 alone retains the 4,092/4,094 matches; FP32 only in GEMM2 does not reproduce the kernel-side row.

### 1.3 What I could not reproduce, and the supported conclusion

I could not independently regenerate the real-weight GEMM accumulators, the 4,096/4,096 input/oracle reconstruction, or the h/a/y intermediates. The 28,322,816-byte weight slice was deleted, and the retained scripts require that absent directory. No actual WGMMA/MMA intermediate or exact hardware accumulation order was retained. The L31.r3 row-803 mechanism and the 47–49-ULP rows also remain inferred from statistics, without element dumps. These limitations are accurately acknowledged in the analysis (MEASURED: source inspection of `l59r2/*.py` and the retained JSONs).

The defensible conclusion is: **a GEMM1 near-tie propagated through GEMM2 and RMS norm is strongly supported as the cause of this L59.r2 row, and the old single-row gate is unsound here.** It is not a proof that M0d has no defect on this row or elsewhere. The models are defect-free stand-ins, not the exact hardware arithmetic; the remaining 2–4 element discrepancies and actual kernel intermediates are unresolved. Calling confidence “high” for this one mechanism is reasonable; generalizing “no M0d defect” is not.

A smaller reproducibility note: scanning every retained realprobe2 `*.log` finds 72 successful fast-path prepare lines, not the design's stated 168 (MEASURED: Python regex over `h200/results/realprobe2_20261104T141417Z/**/*.log`). The timing ranges themselves reproduce: cold build 153.5–153.9 s and test 9.89–10.22 s; steady repack median 0.20 s, short test 0.29–0.33 s, full test 1.05–1.11 s. The 168 count may include rebuilds that did not log a successful prepare, but it needs a precise citation.

The sealed gate outcome remains DOES NOT SUPPORT: C1, C2, and valid-dose Q-row separation fail. Nothing in this review reclassifies that result (MEASURED: `OPERATOR_REPORT.md` and `PREREG_v3.md`).

---

## 2. Detection: what each check really covers

### 2.1 Exact checks

| check | real defects it can catch | important misses / required correction |
|---|---|---|
| X1 inverse repack | Wrong native-to-bank row/K/nibble permutation, truncated or partial repack, lossy SC6 packing, wrong bank-slot/native association when the independent inverse is correct | It cannot see a kernel that reads an otherwise correctly reconstructed bank differently, a wrong global scale, a wrong runtime PRMT/SC6/dq4 decode, or a shared forward/inverse misunderstanding. In particular, the table overclaims runtime PRMT/SC6 verification: byte inversion does not execute the device decode. Add independent device-decode known answers offline. |
| X2 map and offset | Noncontiguous expert map, wrong local offset, wrong bank expert order together with X1 | Add `moe_ep_size == 8` and `0 <= moe_ep_rank < 8`; offset = 32*rank and 256 globals alone also admit unintended configurations. It does not verify upstream router IDs or later map mutation. The required attributes do exist in stock `FusedMoE` (MEASURED: `fused_moe_triton/layer.py:376-379`). |
| X3 one-hot response | Gross shifted/swapped/dropped experts, output-row permutation, wrong slot-to-expert finalize, many wrong-mask errors | Only adjacent-oracle comparisons are specified; a nonadjacent wrong expert can escape if X1 is also wrong, and small routing-weight/norm errors are outside its purpose. It exercises iso32, not the other job widths. Specify local experts 0 and 31, zero-norm outputs, and exactly what “zero/nonzero pattern” means. |
| X4 norm known answer | Wrong eps/gain centre and an oracle norm formula that disagrees with stock's actual module | One seeded small input does not cover outlier/epsilon-sensitive distributions or post-start mutation. It validates the oracle against stock; arithmetic comparison is still needed to connect the kernel to that validated oracle. |
| X5 defines/source/library | CUDA text drift, disallowed define tuples, a library that changes during a process | A same-process digest is largely tautological while `_LOADED` caches the module. Without a pre-pinned digest it does not prove that the first loaded library is the qualified one, nor cross-rank identity, compiler/codegen equivalence, or ABI correctness. “Two builds were not reproducible” must not turn into an unpinned pass. Hash the effective build configuration as well, including appended defines/architecture, and verify all ranks. |
| X6 bank hash/guards | Bank mutation between hashes and linear out-of-bounds writes immediately adjacent to guarded allocations | It misses nonadjacent writes, most scratch-interior corruption, checksum collisions, every later-serving corruption, and any call made after the final check. The final hash/guard read must follow the arithmetic gate and every T-sweep call, not merely X1–X6. |
| X7 no-local-routes zero | Gross mask/offset mistakes and nonzero garbage when no local expert is routed | One T8/seed-999 pattern cannot cover other offsets, mixed routes, dropped routes, or wrong weights on actual local routes. |
| X8 bit repeatability | Some races, uninitialized reads, and state-dependent nondeterminism on the tested calls | It misses deterministic semantic errors, a race producing the same bits twice, and later-call/later-serving state. Two calls are not a race-freedom proof. Compare the whole call sequence where state is implicated and retain the long queued/synced soak offline. |
| finite/T-sweep | Nonfinite outputs and some repeatability problems at the sampled sizes | It supplies no arithmetic oracle check at the non-iso1024 widths. Explicitly reject NaN/Inf in outputs, references, and both statistics; “exceeds bound” alone can let NaN pass in some comparison styles. |

Source evidence: the existing `_self_test` is at `muse_spark_fast_moe.py:4081-4118`; `_build_weights` takes global scales through `fast.weights` at lines 3926-3939; `_self_test` passes those same scales to the oracle at lines 4085-4109; the dispatch between small and main builds is at lines 3806-3810; the WGS N-tile switch is at lines 2593-2601.

### 2.2 The two block statistics

**Bias** catches coherent away-/toward-zero errors over significant elements. It separates Q-expert and K-expert ± at 12.7–19.0 times the measured worst clean bias (MEASURED: raw defect records). It should also catch sufficiently large dense scale, norm, or epilogue biases.

It misses or can miss:

- sign-balanced corruption, permutations, and errors whose away/toward components cancel;
- sparse or sub-threshold systematic errors, and errors confined to elements below the block's significance cutoff;
- a defect in a different WGMMA width, chunk regime, or real activation distribution;
- any semantic error shared by kernel and oracle.

**Excess** catches energy beyond one BF16 grid step. K-scale16 is separated by 80.9 times measured clean noise (MEASURED: raw defect records). O-group16 at block level is not measured. Diluting its weakest row value 0.0922168818 by sqrt(32) gives approximately 0.0163, or 6.0 times the candidate bound, but equal row norms and transfer from mixed T128 to iso1024 are assumptions, not a block measurement (CLAIMED from the retained row defect; the design correctly schedules a block planting).

Excess is zero by construction for every one-step disagreement. Both statistics dilute localized errors. Under equal row norms, the proposed block limits correspond to a single-row |bias| of 4.162 steps and row excess of 0.015275 (MEASURED: 0.1300635542*32 and 0.002700335725*sqrt(32)). The stated blind spot is therefore broader than “a one-step defect in one row”: a multi-step localized event or a coherent error over one whole row can also pass.

### 2.3 Defects that can reach generated tokens unseen

1. **Width- and routing-specific arithmetic.** Iso1024 has 32 rows per expert and NTT=4 throughout its large-build chunks. The small-build probe repeats only T32, again NTT=4. Real serving has variable expert counts and other `WGSMMA<NTT>` specializations, mixed jobs, T4/T8/T24 tails, and T40-and-larger graph buckets. The T-sweep's finite/repeat checks cannot see a deterministic wrong accumulation or epilogue confined to those cases. This is the clearest path to altered BF16 outputs and then altered tokens (MEASURED: `_isolation` lines 4017-4025, `_run` lines 3806-3810, and WGS switch lines 2593-2601).
2. **Shared kernel/oracle semantics.** Global scales are taken from `fast.weights` by both paths. A wrong gate/up global-scale column, a shared stock-first-rounding error, or a shared activation-model error can pass every oracle comparison. Real gate/up columns differ materially, so this is not hypothetical. X1 does not own global scales, and synthetic-weight independent qualification does not prove real-weight semantics (MEASURED: `_build_weights`, `_self_test`, `_oracle_gemm`, and `dev/kb/serving.md` real-weight facts).
3. **Deterministic sub-threshold defects.** The accepted Q-row fixture already shows that a dense approximately 0.97-step single-row defect is not separated. Biased errors repeated at the same token/channel across layers can amplify even when each local error resembles legitimate rounding (MEASURED: gate Q-row records; token amplification itself remains CLAIMED and untested here).
4. **Post-start and cross-rank faults.** Later scratch corruption, a different rank loading a different library, and mixed fast/stock rank behavior are outside the per-process startup checks. The release soak establishes repeatability on its cases, not cross-rank semantic equivalence (MEASURED: source scope and retained qualification records).
5. **Real activation/routing distributions.** Seeded Gaussian inputs with one local route per token do not establish outlier, multiple-local-route, hot-expert, or true DFlash behavior. A defect gated by those conditions can pass every proposed startup check (MEASURED: design's own section 6).

Any of these can change an expert sum, propagate through subsequent layers, and change generated tokens. The judge requires exact 220-token outputs and stock-level agreement; there is no evidence that an unseen BF16 defect is token-benign (MEASURED: organizer snapshot lines 74-80).

### 2.4 Is the accepted one-step single-row limit acceptable?

Not on the current evidence. The gate batch proves that this defect class is **not separable from FP64-oracle noise**, not that it is harmless. Q-row's valid achieved dose has best separation 1.0476, with weakest excess 0.00186877 and bias 0.94813 (MEASURED: `OPERATOR_REPORT.md` and raw defects). That justifies removing an unsound row gate; it does not justify a correctness claim for the defect.

The unmodified M0d agreement probe is necessary background but still not a boundary-defect test. Before release, either inject the largest accepted deterministic defect in a full-depth eight-rank test and compare outcome rates with stock A/A, or retain an explicit unquantified risk and stop describing the class as covered. At the re-probe stage, record such defects rather than silently treating fallback as proof of safety.

### 2.5 Do the defect tests cover real failures?

Only a narrow subset. K-expert ± and K-scale16 go through the kernel and are useful end-to-end arithmetic fixtures. Q-expert and O-group16 modify outputs and therefore validate the statistic, not a real kernel fault path. O-group16 has not yet been measured in its intended block unit. The plan has no complete fault-injection matrix for X1–X8, runtime decode, global-scale selection, other NTT widths, guard violations, chunk handoff, or cross-rank library disagreement (MEASURED: `gate_probe.py:268-328` and design section 5).

Required: for every check, at least one real or faithful injected failure, a control proving the injection reaches its intended path, and a clean control. Add defect classes not represented in the current calibration set before treating the test suite as general.

---

## 3. False fallback, overfitting, and cost

### 3.1 Margin and exposure

The bounds are extrema-derived geometric midpoints from the same 21 failure-enriched items on four layers. They are not confidence limits and encode no false-fallback budget (MEASURED: PREREG and recomputation). Using both arms does not provide two independent observations of every event: L31.r3 block 25 is the leading bias event in both, and L59.r2's leading row event is shared as well.

The measured noise-side margins are 3.57x for bias and 8.99x for excess. The measured weakest-defect/bound margins are also 3.57x and 8.99x. These are useful engineering margins, not evidence that the max/min transfer to 480 items (MEASURED: recomputation). The worst bias event is especially heavy-tailed: three additional same-sign events of its size would give 0.1093 and pass, while four would give 0.1457 and fall back; the design's “about three” wording is fair, but this is not a distributional bound (MEASURED: 0.0364292*3 and *4).

O-group16 remains an unmeasured dilution claim. Small-T calibration is also only a candidate heuristic until Part A is measured; the sqrt(N*D) formula does not become a statistical bound by being predeclared.

### 3.2 What the proposed held-out re-probe establishes

The clean held-out set is 20 of 480 items = 4.17%, on 6 of 60 layers = 10.0%; together with the derivation layers, 10 of 60 layers = 16.67% have any evidence. Part A has 4 items/128 blocks for small-build derivation; Part B has 20 items/640 blocks per build (MEASURED: design item list and arithmetic).

For zero failures in 20 independent items, the exact one-sided 95% Clopper–Pearson upper bound is `1 - 0.05^(1/20) = 0.13910834`, i.e. 13.91% per item, not evidence of a low deployment fallback rate (MEASURED: independently recomputed). A naive block-level calculation over 640 blocks gives 0.46699%, but blocks within an item share weights, norm gain, and seeds, so that is not a valid independence claim.

At that 13.91% item-rate bound, an independence illustration gives 66.77 expected fallback items among 480, 69.83% of layers with at least one fallback, 41.90 affected layers out of 60, and only 30.17% of all-fast MoE savings retained. These are consequences of the confidence bound, **not estimates that the true rate is that high** (MEASURED: arithmetic; independence is a CLAIMED model).

For a 95% demonstration that fewer than 1% of layers have any fallback under independence, the per-item rate must be below `1 - 0.99^(1/8) = 0.00125550`; zero failures would require about 2,385 independent items. Even zero failures on all 480 gives only a 0.62217% item upper bound and approximately a 4.86% upper layer-affected rate (MEASURED: independently recomputed). The deployment's finite 480 items can of course be checked directly at actual startup, but this 20-item probe cannot pre-certify the other 460.

The positive reading: the probe can catch gross threshold errors on six new layers, tests all eight ranks on two of them, and can validate the exact five planted fixtures on those exact inputs. The zero-fallback/no-widening rule is good discipline. It must be reported as a smoke/transfer test, not a false-fallback-rate certification.

### 3.3 What one fallback costs

There is no cross-rank vote. One stock rank makes the layer's all-reduce wait for stock while other ranks still compute fast and then wait; the layer also has a mixed numerical path rather than pure-stock or pure-fast numerics (MEASURED: source behavior; full TP8 timing is not measured).

Using the measured M0d/stock MoE ratios and the project's EP8-corrected share model, one fallback in one of 60 layers removes 1/60 = 1.6667% of the all-fast MoE saving (MEASURED ratios; CLAIMED model):

| verify T | M0d/stock r | MoE share s | stock-step increase | relative to all-fast step |
|---|---:|---:|---:|---:|
| 8 | 0.529 | 0.31 | 0.24335% | 0.28496% |
| 32 | 0.608 | 0.41 | 0.26787% | 0.31916% |
| 128 | 0.367 | 0.47 | 0.49585% | 0.70585% |
| 256 | 0.335 | 0.46 | 0.50983% | 0.73452% |

Sources: r is MEASURED in `dev/kb/serving.md` M0d qualification; s is the document's EP8-corrected model, not a measured full-node share. The formula is `1-s+s*((59*r+1)/60)` versus `1-s+s*r` (MEASURED arithmetic over those inputs; CLAIMED serving model). One fallback is affordable in isolation; a poorly calibrated per-item rate quickly destroys the gain because every rank waits.

---

## 4. Constraints, determinism, small-T, and startup

### 4.1 Python-only/device-code identity

It is achievable in principle: the inverse, statistics, hashes, and guards can be written in Python/torch, and 4-KiB guard offsets can preserve the inner bank/scratch alignment. Moving the fast-module import and watchdog start into `prepare_layer`'s `try` touches Python only (MEASURED: `muse_spark_nvfp4_moe.py:129-136` and `muse_spark_fast_moe.py:4163-4186`).

It is not demonstrated by the design. There is no implementation, no CUDA-string equality proof, no rebuilt device-code comparison, and no new module/patch hash. The loaded `.so` need not be byte-reproducible across independent builds. X4 additionally calls stock GPU code, so the claim must be scoped to the custom CUDA source, not every GPU operation. Require an actual diff proving `CUDA_SRC`/`CPP_SRC` unchanged and device-code equality for every allowed define state.

### 4.2 Determinism across ranks and repeat calls

M0d has strong measured per-process repeatability on qualification cases: 28,000 queued + 672 synced + 2,000 mixed + 308 prefill replays and eight 60-layer chains with zero differing elements (MEASURED: retained qualification summary as recorded in `dev/kb/serving.md`). X8 adds a useful real-weight check on each tested call.

There is no basis to claim cross-rank determinism. Inputs legitimately differ by `lo`, weights differ, stock is not bit-stable on every case, X5 compares only within a process, and fallback decisions can differ by rank. The design must validate each rank independently and check loaded-library identity across all eight. Mixed fast/stock ranks are not bit-equivalent to either pure state; their agreement remains an end-to-end question (MEASURED: source and retained stock A/A records).

### 4.3 Small-T bound derivation

Using one oracle is valid because tokens are independent in the isolation construction. Running the small build as 32 T32 calls does exercise a different scheduling path while preserving block outputs.

The derivation is nevertheless only a heuristic candidate:

- Part A contains 4 items/128 blocks on 3 layers, and no stock arm.
- Every small-build measurement is still NTT=4; it says nothing about other job widths or mixed routing.
- sqrt(N*D) has no false-fallback confidence interpretation and cannot transfer to a new unit.
- If Part A fails to separate, shipping the decode-relevant small path with only X1–X8 would be a substantial coverage reduction; the design correctly says not to propose that release without Yannic.

Require a separate sealed small-bound artifact computed after Part A and before the Part B process starts. Part B must refuse to run if that artifact is absent or inconsistent.

### 4.4 Startup time and judge limits

The 40–70 s estimate is arithmetic from 60 * 0.65–1.15 s and is CLAIMED, not measured. Its components are plausible but unvalidated: inverse gathers are not equivalent to a bandwidth-only copy, the larger iso1024 FP64 oracle has more work than today's short sweep, and eight CPU processes may contend during their Python loops. The transient FP64 dequant also has more temporary tensors than the design's simple 0.5 GB accounting suggests, although it is the same kind of per-expert operation as today's oracle (MEASURED: `_dequant` and `_oracle_expert` source; time/memory estimate remains CLAIMED).

The measured basis supports the current comparison: steady repack 0.20 s, short self-test about 0.30 s, full self-test about 1.05–1.11 s, and the first-layer cold test 9.89–10.22 s with 153.5–153.9 s racing builds (MEASURED: retained realprobe2 logs). It does not prove the new total.

Startup is not TTFT when it finishes before requests are accepted, and parallel ranks make 40–70 s a wall estimate rather than 8 times that amount. It still consumes the check/scored-run envelopes: 35 minutes for a check in the project records and 90 minutes for a scored run in the organizer snapshot. A first build of about 154 s plus 40–70 s is about 194–224 s before other server warmup, which appears affordable, but a fallback can additionally require stock Marlin preparation/JIT (MEASURED: rules and retained timings; total affordability is CLAIMED until measured on the full server).

Acceptance requires one full 60-layer/eight-rank startup measurement with per-stage times, memory, fallback inventory, and judge-default environment. A 24-item single-rank re-probe cannot establish that total.

---

## 5. Size and materially simpler alternatives

The frozen patch is 229,966 bytes in 4,271 diff lines, and the new module alone is 4,186 lines (MEASURED: `wc -c -l serving/release_m0d_20261104/patch.diff` and the module). Against the new 409,600-byte rule it uses 56.1%, leaving 179,634 bytes. The current core input/gate/self-test functions total 97 lines by Python AST (MEASURED: `_synthetic` through `_self_test`). The old local checker still enforces 720 KB and must be updated before relying on it (MEASURED: `dev/kb/serving.md` 2026-11-05 rule update).

An exact proposed line count is impossible because X1 and the other checks are not implemented. A reasonable planning envelope is 300–550 added Python lines for X1–X8, block statistics, and plumbing, with 60–97 current core lines removed or replaced: net +200–450 lines in the module, excluding external fixtures (CLAIMED: decomposition of the specified functions, not code). Byte headroom is adequate; reviewer complexity is the real constraint. A large inverse repack plus seven other subsystems makes the already monolithic module harder to upstream.

A materially smaller, sound split is:

- **At every startup:** X1 inverse repack, X2 with full EP-size/rank checks, existing exact norm guards plus the X4 known answer, X7 zero, nonfinite checks, and the narrow block gate with fail-closed fallback and full statistics logging.
- **Offline qualification:** device-decode known answers, library reproducibility/cross-rank hashes, guard and corruption campaigns, all WGMMA widths and graph buckets, chunk handoffs, long queued/synced soaks, and independent real-weight global-scale/rounding references.
- **Drop as redundant:** X3 where X1 plus arithmetic already proves slot identity, and routine per-layer X5/X6/X8 if their stronger offline counterparts exist. This removes roughly 100–175 lines from the proposal's envelope without weakening the principal startup checks (CLAIMED: same decomposition).

This is not permission to hide defects behind fallback. Every injected exact-check failure must have a test proving it fails closed and is logged, and no failed validation may be cured by widening a threshold. If the project cannot demonstrate the other-width/global-scale coverage offline, the simpler startup is insufficient and those checks must remain in scope.

---

## 6. What must exist before a third H200 start

### 6.1 Implementation and local evidence

1. The new module and two fail-safe plumbing changes, with actual added/removed line counts and a 400-KB patch check.
2. Proofs that custom `CUDA_SRC` and `CPP_SRC` are unchanged, followed by device-code equality for every allowed build state and the new module/patch hashes.
3. CPU fixtures for inverse(forward(x)) on random and real slices, retained block-statistic reproduction, X3 edge ranks, X4 stock-norm semantics, independent global-scale selection, nonfinite handling, and every fallback/latch branch.
4. A fault matrix covering every exact check, every required arithmetic fixture, both builds, all shipping widths/regimes, and negative controls proving each injection is real. O-group16 must be measured inside an iso1024 block.
5. The agreement-probe result required by the design. If it fails agreement, the re-probe should not proceed; if it cannot establish meaningful fast coverage, Yannic must decide explicitly.

### 6.2 New pre-registration and scripts

Create a new pre-registration and new seals; never edit PREREG_v3 or earlier packets. Fix before data:

- exact items, seeds, paths, build/define states, and coverage matrix;
- large-build bounds, the Part A small-bound computation and sealing order, and the rule for insufficient separation;
- clean/defect dose rules, all exact-check expectations, nonfinite behavior, and O-group16's block construction;
- the definition of false fallback across any check/either build, the meaningful sample/budget claim, and the zero-fallback/no-widening/no-rerun rule;
- complete-record requirements, raw output schemas, summary verdicts and exit codes, startup/time caps, and incomplete-vs-negative outcomes;
- what is merely a smoke test, what would authorize a release, and what requires a later full-node agreement test.

The scripts must implement those rules mechanically, with a fresh results directory that refuses prior contents, pin verification before load, a same-file warm-up after VM restart, hard `[path]` checks for both builds, cleanup and independent stop/fuse receipts, and no old-result reuse. A numerics-only run can state why nsys is skipped. If startup performance is used as an A/B claim, add the appropriate balanced A/A timing protocol and P4 logging rather than borrowing the numerics-only exemption.

### 6.3 Reviews and authorization

Both the exact new module md5 and the exact new harness/prereg packet need independent review, including a vendor other than the builder. This review covers the proposal only; changes require re-review. Then obtain Yannic's explicit third-start GO, a fresh strictly-under-$3/GPU-hour price gate, one start attempt within the hourly limit, and confirmation that the approved GPU-minute envelope still covers the sealed worst case.

### 6.4 Budget credibility

The retained accounting is 11.7167 of 45 GPU-min used, leaving 33.2833; a 20-GPU-min worst case leaves 13.2833 (MEASURED: gate operator report and subtraction).

The 8.5–9.5 GPU-min expectation is plausible as an operational estimate, not a validated forecast (CLAIMED). The supporting measurements are a 168.2 s two-build warm stage, 19.025 GB fetched at 283.53 MB/s in the gate batch, 91.52 MB/s as a more conservative download basis, roughly 2.7 s per old item including stock, and an overlapping 261.69 s stock warm stage that the new plan omits (MEASURED: retained stage JSON/logs). Removing stock, overlapping a roughly 21.7-GB fetch with build/measurement, and processing 24 items can fit the proposed central range if the new checks average about 3–4 s per item.

The 20-minute worst case is credible only with the new 16-minute launcher hard end and independent stop fuse actually implemented and reviewed. Added width/defect coverage or slower X1–X8 invalidates the current estimate and requires a new sealed breakdown. The proposed re-probe does not include time for the full 60-layer/eight-rank startup validation required above; that is a separate evidence gap, not free slack.

---

## Bottom line

Proceed with the analysis and a corrected implementation, not with the design verbatim. The strongest facts are the independently reproduced L59.r2 mechanism, the exact candidate-bound arithmetic, and the clear failure of the old single-row gates. The blocking work is to turn a promising NTT=4 statistical check into a path-complete, independently anchored test plan, to state its residual correctness risk honestly, and to stop treating 20 clean pairs as deployment-rate evidence.
