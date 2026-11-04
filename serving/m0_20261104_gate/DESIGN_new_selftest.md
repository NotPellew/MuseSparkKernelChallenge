# DESIGN: the replacement self-test for M0d (proposal, not code; written 2026-11-04 20:33 UTC, `date -u`)

This is a design for review. Nothing here is built.

**Status:**
- The gate measurement's sealed verdict stands: **exit 1, DOES NOT SUPPORT**. This design uses its block-level numbers as
  data and does not reinterpret that verdict.
- Yannic decides whether the work goes ahead. Box work waits for his third start, which comes after tomorrow's agreement
  probe.

**Labels:** MEASURED = a named record. CLAIMED = estimate or inference, with its basis.

**The design in one paragraph.**
1. Exact integration checks come first.
2. Then a narrow arithmetic gate on iso1024 expert blocks only (signed bias and excess), with bounds that stay
   candidates until a held-out re-probe.
3. Every single-row L2 gate is removed.
4. A defect of about one step on a single row is **not** covered, and this is accepted openly (section 3).

**Relaxations against the PREREG_v3 required list:**
- Q-row is dropped; it cannot be separated.
- O-group16 moves from row to block level and must be re-measured there.
- The small-T build's arithmetic gate needs a measurement this batch did not make (section 2).

**What changes in code.** Only the module's Python self-test and two lines of fail-safe plumbing. The CUDA text stays
byte-identical, provable by device-code equality as for M0b to M0d. The module md5 and the release package are new.

**Startup basis (MEASURED, realprobe2 logs, 168 prepare lines, bank 0.8203 GiB per (layer, rank)):**
- steady layer: repack 0.20 s, short self-test 0.30 s, full self-test 1.05 s;
- first layer: build 153.5 to 153.9 s with 8 ranks racing, repack 1.5 to 1.6 s, test 9.9 to 10.2 s.

## 1. Exact checks first

All checks run inside `prepare_layer`, **before** the checkpoint tensors are freed. So every failure can still serve
stock, and none needs an abort.

"Latch" means `_GIVE_UP`: every later layer of the process serves stock. It is used for deterministic code, format or
memory faults that would recur.

| # | check | catches | startup cost (CLAIMED, basis) | Python only, CUDA identical? | on failure |
|---|---|---|---|---|---|
| X1 | **Inverse repack, byte for byte.** A new inverse, written from the documented bank layout (`_wgs_copy` docstring) and not by calling `_wgs_copy`, maps each expert's bank slice back to native code and scale bytes and compares them with `gate_up_proj`, `down_proj` and both scale tensors. A CPU fixture proves inverse(forward(x)) = x on random bytes and real slices. | wrong nibble, row, k or scale layout; expert order in the bank; PRMT / SC6 scale transforms that are inexact on these weights; truncated or partial copies; corruption during repack. Not: a layout that forward and inverse agree on but the kernel reads differently (that is for the arithmetic gate and the qualification) | 0.1 to 0.3 s per layer: the same data movement as the MEASURED 0.20 s repack (reads 0.82 GiB of bank and 0.84 GiB of natives). 6 to 18 s per rank over 60 layers. Per-expert transient under 60 MB | yes (torch gathers) | stock + latch |
| X2 | **Expert map and offset identity.** The existing `_check_ep` (one contiguous block of 32), plus `local_expert_offset == 32 x EP rank` and `global_num_experts == 256`. Bank slot e is native expert e, by X1 | wrong map, or wrong offset across EP ranks | about 0 | yes | stock + latch |
| X3 | **One-hot response per local expert.** On the existing iso32 batch (token e routes only to local expert e): finite; zero / nonzero pattern exact; token e's output is at least 10x closer (rel L2) to oracle(e) than to oracle(e - 1) and oracle(e + 1). This is a gross identity test, not a rounding test: legitimate single-row error is at most about 8e-3 (MEASURED maximum 7.5e-3), and a wrong expert is order 1 | swapped or shifted experts; wrong slot-to-expert finalize | two extra iso32 oracles, 0.02 to 0.05 s (a small part of the 0.30 s short sweep) | yes | stock + latch |
| X4 | **Norm.** The existing guards: `_check_norm` (type, eps 1e-8, [4096]) and `_kernel_norm_weight` (1 + bf16(w') == eff exactly). New: a known-answer test that runs stock's own `post_expert_norm` module on a seeded [8, 4096] input and compares it with an FP64 evaluation of the oracle's weight-first formula, within 1 BF16 step per element | eps or gain-centre drift; the oracle's norm semantics drifting from stock's module (part of the shared kernel-and-oracle class) | under 1 ms | yes | stock + latch |
| X5 | **Define allowlist and loaded library.** The defines tuple must be in a frozen allowlist of the qualified M0d tuples. The md5 of the module's CUDA source string must equal a frozen value. The sha256 of the loaded `.so` is recorded and must be equal for every layer of the process. The digest is pinned in advance only if two independent box builds give identical bytes (not measured, so not pinned now) | a wrong build or defines; source drift; a stale or different library loaded mid-process | about 0.05 s once per process (hash a few MB) | yes (hashlib) | latch |
| X6 | **Bank hash and guard bytes.** The bank gets 4 KiB pattern guards before and after it (the kernel gets the inner, aligned view); so does the shared scratch. A GPU checksum of the bank is taken after X1. Before the natives are freed, the checksum is retaken and the guards are checked | kernel writes into the bank or past scratch during the startup tests. Not: corruption later in serving (there are no runtime checks) | 2 checksums of 0.82 GiB, 1 to 3 ms at HBM speed; guards a few KiB | yes | stock + latch |
| X7 | **No-local-routes exact zero** (existing; T8, seed 999) | wrong masking or offset | existing | yes | stock + latch |
| X8 | **Bit-repeatability** (added by me). Every self-test call runs twice and must be equal bit for bit. Basis: M0d is bit-repeatable (MEASURED, release soak: 28,000 queued + 672 synced + 2,000 mixed + 308 prefill replays, 0 differing elements; 8 sixty-layer chains bit-exact) | races; stale or uninitialized scratch reads that vary; nondeterministic memory faults | doubles the kernel calls, not the oracle: CLAIMED +0.05 s per layer | yes | stock + latch |

**The T-sweep stays, for exact checks only.** The first layer keeps the full sizes, including the 385 / 400 chunk tails;
later layers run T16 / T128. On each: finite output, X7 and X8. The row, batch, expert and pooled L2 gates are deleted.
They are unsound on peaked rows: one legitimate flip fails them (MEASURED, DIAGNOSIS_fallback and the gate batch).

**The fail-safe gaps (Kimi K6), Python only:**
- Move the fast-module import inside `prepare_layer`'s try (`muse_spark_nvfp4_moe.py:129-136`), so an ImportError falls
  back to stock.
- Start the watchdog inside the try, so a thread-start failure also falls back.
- Unchanged: once the natives are freed, forward-time errors (metadata, `TORCH_CHECK`) still fail loudly with no stock
  path. This design adds no check after that point.
- K5 (a build stall consuming the check's time) is unchanged.

**Cost (CLAIMED).**

| item | estimate |
|---|---|
| exact checks per layer | 0.15 to 0.35 s (X1 dominates) |
| arithmetic gate per layer (section 2) | 0.3 to 0.6 s |
| repack (existing) | 0.20 s |
| **total per layer** | **0.65 to 1.15 s**, against 0.5 s today |
| 60 layers, per rank | 40 to 70 s, against about 30 s today |

- The ranks run in parallel, so this does not count toward TTFT.
- Memory: X1 needs under 60 MB of transients per expert. The FP64 oracle peaks at about 0.5 GB per expert step
  (CLAIMED: dequantized W13 + W2 at 0.40 GB), the same kind of transient as today's (F10: 2.23 GiB stays reserved after
  startup; SGLang empties the cache before measuring). Persistent: only the guards, a few KiB.

## 2. The narrow arithmetic gate

**Unit.** An iso1024 block: one local expert's 32 rows x 4096.

**Inputs.** The module's own `_isolation(1024, 256, lo, seed 8024)`, the exact construction the gate batch measured
(`gate_probe.py` `ISO_T`, seed 7000 + 1024).

**Statistics.** Per block, both statistics; a layer fails if any of its 32 blocks exceeds either bound:
- two-sided |signed bias| over significant elements (2^-8 of the block maximum);
- `excess`: error beyond one step, L2 over the block norm.

**Basis** (MEASURED, gate batch; 21 items x 32 blocks per arm; large build):

| statistic | worst clean noise (both arms) | weakest required defect at its achieved dose | ratio | candidate bound |
|---|---|---|---|---|
| bias | 0.0364 steps | Q-expert 0.464 (K-expert 0.692, K-expert-neg 0.677) | 12.7x | 0.130 |
| excess | 3.0e-4 | K-scale16 0.0243 | 80.9x | 2.70e-3 |

- `bias statistic viable: yes`.
- Q-expert and the K-expert pair are caught only by bias; K-scale16 only by excess. So both statistics are needed.
- The candidate bounds stay **CANDIDATES ONLY** until the held-out re-probe (section 5). They do not transfer to
  iso32 or iso128 blocks, which are not used for arithmetic gating at all.

**The bias margin is thin in a known way** (CLAIMED from `L59R2_ANALYSIS.md` section 6):
- The worst bias block (L31.r3 block 25, 0.036) is one row's common-mode event (row 803, bias −1.35 over about 2,800 of
  the block's elements).
- So the candidate 0.130 tolerates about 3 such events in one block, not more.
- The re-probe records every block's event count.

**O-group16 at block level is not measured.** It was planted on a T128 row.
- By dilution, its weakest row excess (0.092) gives about 0.016 in a block, 54x the block noise (CLAIMED).
- The re-probe plants it inside an iso1024 block.

**Placement.** In prepare, after X1 to X6 and before the natives are freed, once per (layer, rank). It replaces today's
iso32 / iso128 and T gates. The same oracle output serves both builds.

**Both builds.**
- **Large build (MEASURED).** One T = 1024 call, chunked 384 / 384 / 256: what the batch measured.
- **Small-T build (`OKC` Arm A, 4 <= chunk <= 32; the decode path), NOT measured.** It runs as 32 calls of T = 32, each
  one expert's block, on the same inputs and oracle. Its arithmetic order differs, so the large build's noise may not be
  assumed for it.
- **Until Part A of the re-probe measures it, no bound is applied to the small build.** Its block statistics are logged
  only, and its startup coverage is X1 to X8.

**Getting inputs without new assumptions:**
- the large build uses the same seed, construction, width and chunking as measured;
- the small build's bound comes only from Part A, on items already used for derivation, and is fixed before any
  held-out item is evaluated;
- no iso32 / iso128 bound is derived.

**On failure:** stock for that layer, no latch (as today), and the 32 blocks' statistics are logged.

## 3. The accepted limit, stated openly

**A defect of about one step on a single row cannot be detected by this self-test, or by any self-test that compares
one row with an FP64 oracle on these weights.**

- **Evidence (MEASURED).** The planted Q-row defect (0.97 steps, dense, on one T128 row) reached at best 1.05x the
  legitimate noise (row excess). Its bias was 0.70x and `ulpmax` 0.04x.
- **Why.** Legitimate single rows carry common-mode shifts of up to |bias| 1.35 steps. They come from one intermediate
  flip on the dominant gain channel, spread by the RMS norm (`L59R2_ANALYSIS.md` sections 3 and 6): L31.r3 row 803 in
  both arms, L1.r0 row 995 in M0d only.
- **What falls in this class (CLAIMED examples):**
  - a wrong routing weight or norm factor for one token;
  - a per-token epilogue error below about 1 %;
  - a deterministic, small, row-dependent scratch fault;
  - errors confined to shapes the self-test does not run.
- **What covers part of the class instead:**
  1. **Bit-repeatability** (X8 at startup; the release soak, MEASURED 0 differing elements). It catches only
     *nondeterministic* per-row faults.
  2. **The qualification's independent reference** (`m0_box.py` `ref_models`, `indep_bit_equal == 1`). It catches
     deterministic semantic errors, but only at qualification time, on the board's synthetic weights, and not on real
     weights or at serving startup.
  3. **The judge's agreement check against stock.** End to end, and only if a token changes.
- **Nothing covers a deterministic, at-most-one-step, single-row error on real weights at startup.**
- **This is a relaxation.** It holds only together with the exact checks, the block gate and the held-out re-probe of
  this design.

## 4. L59.r2 in this design

- **The case** (`L59R2_ANALYSIS.md`, high confidence): a GEMM1 near-tie at 1.24e-4 of a step, carried to a 2-step dominant
  element plus a common-mode shift. Both kernels have it, and defect-free FP32 models reproduce it.
- **No single-row gate, so it cannot cause a fallback.** At block level one such row adds about 3.2e-4 to its block's
  excess, against the 2.70e-3 candidate (about 8.5x margin), and about 0.005 to its bias, against 0.130 (CLAIMED,
  dilution with equal row norms). The measured block noise already contains this class of event.
- **If document A had not settled it,** a shared 2-step error of unknown origin would still sit inside the accepted-limit
  class. The design cannot see it, benign or not. The re-probe would then need, before any release, a CPU FP32-model
  trace (as in A) of every clean row with a dominant disagreement of 2 or more steps.
- **What stays in the design anyway:** the re-probe records those rows, so any new event can be traced the same way.

## 5. Held-out re-probe plan (one box session; needs Yannic's third start)

**Items.** Fetch 21.7 GB, under a 25 GB cap.

| part | items | role |
|---|---|---|
| A, derivation | original items L1.r0, L31.r3, L59.r2, L59.r6 | the small build's block noise and its planted-defect values |
| B, held-out | **all 8 ranks of layers 17 and 44**, plus L6.r3, L24.r5, L38.r1, L52.r7 (20 pairs) | validation on layers no bound or diagnosis has used (those were 1, 2, 31 and 59) |

**What runs per item:**
- the **new module's own prepare** (after its two reviews), with X1 to X8 and the gate;
- the planted block defects at the batch's doses: Q-expert, K-expert ±, K-scale16, and O-group16 inside an iso1024
  block;
- full records: block statistics, every row with a dominant disagreement of 2 or more steps, the minimum X3 identity
  ratio.

Stock is not run, which saves its 230 s JIT; this run has no stock question.

**Pre-registered, sealed before the run:**
- **Small-build bounds** come from Part A by the same rule: sqrt(N x D) at R = 4, both statistics. They are computed
  before any Part B item is evaluated. If Part A does not separate, the small build gets no arithmetic gate, and the
  release is not proposed without Yannic.
- **PASS** needs all three:
  1. **zero false fallbacks** on the 20 clean held-out pairs, from any exact check or the gate, in either build;
  2. every planted required block defect fails the gate on every pair at its achieved dose;
  3. X1 to X8 pass on every clean pair.
- **Any false fallback goes to Yannic as written.** It never leads to a wider bound or a re-run.

**What it can show (CLAIMED).** Zero false fallbacks in 20 pairs bounds the per-pair rate at about 15 % (95 %, rule of
three). That is far from the rate that keeps all 8 ranks of a layer fast, which is (1 − p)^8. It catches gross
mis-calibration only, and the document must say so.

**GPU-minutes (CLAIMED; basis is the gate batch, MEASURED):**

| step | minutes | basis |
|---|---|---|
| VM start | 1.1 | |
| sync and preflight | 1.3 | |
| launcher | 5.2 to 6 | preflight 0.2; fetch 21.7 GB at 91.5 MB/s, about 4.0, beside the build (2.5); measuring overlaps the arrivals at about 3 to 4 s per item (the batch: 2.7 s per item including stock); tail and cleanup 1 |
| fetch-back and stop | 0.7 | |
| **expected total** | **about 8.5 to 9.5** | |
| **worst case** | **20** | 1.1 + 1.5 + the 16-minute launcher hard end + 1.4 |

Of the 33.28 GPU-minutes left, at least 13 remain after the worst case.

**I would recommend not doing the re-probe if:**
- tomorrow's agreement probe fails;
- either review of the new module finds a BLOCKER;
- the CPU fixtures (X1 identity on real slices, statistics on retained data) fail;
- Yannic does not accept the section 3 limit;
- the price gate fails.

## 6. What this does not fix

- **Agreement with stock.**
  - M0d's dominant-flip rate is 2.13x stock's (C3, report only, MEASURED).
  - Rows with M0d-only common-mode events exist (`L59R2_ANALYSIS.md` section 6).
  - Admission does not move one output bit.
- **Real activations.** The inputs are seeded Gaussians. Outlier channels and the real routing are unmeasured.
- **TP8 / EP8.** The checks are per rank and per layer. There is no cross-rank reduction, real routing distribution or
  60-layer chain on real weights. K4's unqualified graph buckets and K5's build stall also remain.

**How tomorrow's agreement probe changes this plan:**
- **Passes:** implement, run the CPU fixtures and two reviews, then ask Yannic for the third start (section 5).
- **Fails on agreement:** stop; more M0d coverage can only make agreement worse; back to Yannic.
- **Fails to launch, build or meet its deadline (K5):** fix that first; this design is unaffected; the re-probe waits.
- **Passes, but the fast share is unknown or low (speed near stock, no per-rank fallback data):** the agreement evidence
  is weak; proceed only with Yannic's explicit yes.
