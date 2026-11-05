# PRE-REGISTRATION: M0e v2 box smoke test (written 2026-11-05, `date -u` 23:16 UTC; NOT RUN)

**What this is.** One sealed box session for the M0e v2 patch (`patch.diff`, md5 6afbe2f6bdd6579f4c71f4873abf3877).
The new self-test is in it, and the GPU code is byte-identical to M0d.
- It replaces the v1 plan (`serving/m0e_20261105/`). v1 was never run, is unchanged, and must not be started.
- It is a **smoke test**, not a fallback-rate estimate. Zero failures in 20 held-out items bounds the per-item
  false-fallback rate only at **13.9 %** (one-sided 95 %, `1 - 0.05^(1/20)`, independent items assumed).
- **Nothing here authorizes a start.** A start needs Yannic's separate yes, reviews of this exact packet, a fresh price
  strictly under $3/GPU-h, and the operator session in `box/operator/`.
- **Seals:** `PINS_m0e.md5` and `MD5SUMS_m0e` in this directory. The launcher checks `PINS_m0e.md5` first. No earlier
  seal is edited.

**Labels:** MEASURED = a named record or command. CLAIMED = an estimate, with its basis.

## 1. What runs

| stage | what | basis for its time |
|---|---|---|
| preflight | pins, base tree, H200, Docker, image, `/var/tmp` space; a fresh `h200/results/m0e_<UTC>_<id>/`; the patch applied to the pinned base tree; patched files checked against `manifest/tree_m0e.md5`; the container's assembled CUDA SHA256 must equal M0d's `2db4a3d2...`; `patch_md5.txt` written | gate run: about 5 s (MEASURED, its launcher log) |
| NVML sampler (host, throughout) | `nvidia-smi` every 500 ms into `nvml_memory.csv`; bounded by HARD_END, stopped at cleanup | none |
| fetch (host, beside everything) | 24 items, 141 ranges, 21,743,400,960 B, cap 25e9, Part A items first | 77 s at 283.5 MB/s (gate, MEASURED) to 238 s at 91.5 MB/s (realprobe, MEASURED) |
| `01_warm` | own process: build the SC6 main and small libraries; then **full production admission** (`prepare_layer`) on a synthetic layer, then the **real quantization hook** on a fresh synthetic layer. All three gate thresholds are set to synthetic-only infinity (section 3) and restored before the process ends | 168.2 s for the same two builds (gate `01_m0dwarm`, MEASURED) + about 30 s (CLAIMED: two admissions with inverse passes and FP64 references) |
| scorer `warm` (host) | Part A runs only if it prints `WARM CLEAN`; otherwise `10_part_a/skipped` | seconds |
| `10_part_a` | 4 derivation items: clean iso1024 statistics on both builds in production order; the planted defects on the small build | CLAIMED 6 s per item, from the gate's 3.07 s mean per item (MEASURED, 21 items); about 25 s |
| scorer `part-a` (host) | derives the small-build bounds; writes `small_bounds.json` (bound to this patch md5 and M0d's CUDA SHA256) and its SHA256; **frozen before Part B starts** | seconds |
| `20_part_b` | 20 held-out items: production admission, then the clean records, the defects through both builds, the mixed-route mutants; once, the real hook and forward | CLAIMED 6 s per item; about 120 s |
| cleanup, scorer `final` | scratch deleted, container removed, both verified; the verdict | gate: about 30 s (MEASURED) |

**Items** (`manifest/items.json`, unchanged from v1):
- **Part A, derivation:** L1.r0, L31.r3, L59.r2, L59.r6. These layers were already used; nothing from them is called
  held out.
- **Part B, held out:** all 8 ranks of layers 17 and 44, plus L6.r3, L24.r5, L38.r1, L52.r7. No bound, diagnosis or
  design choice has used these layers.

**EP emulation.** One GPU stands for one EP8 rank. During admission and the hook, `get_parallel()` reports EP size 8 and
the item's rank (`m0e_probe.ep_rank`). Everything else is real code:
- the real `MuseSpark1xFp4Experts` and its `create_weights`;
- the real post-expert norm;
- the published Marlin server config.

## 2. Statistics, bounds and defects (fixed before data)

**Block gates.**
- Statistics: iso1024 (seed 8024), `selftest.block_stats`, equal to the sealed `gate_lib` definitions (CPU fixture C1).
- Per expert block: two-sided |signed bias| over the significant elements, and excess.
- Admit iff |bias| < b and excess < e. Comparisons are strict, so NaN fails.

**Main build: b = 0.130, e = 2.70e-3, fixed.**

**Small build: derived in Part A by this rule, and nothing else.** Separately for each statistic (|bias|, excess):
- N = the worst clean value over the 4 items x 32 blocks of the small build.
- D = the weakest valid-dose required defect for that statistic:
  - bias: Q-expert, K-expert, K-expert-neg;
  - excess: K-scale16, O-group16.
- **Separable iff D > 0 and D / N >= R = 4** for both statistics. With N = 0 the ratio is infinite, so the edge case is
  separable iff D > 0.
- **Bound = sqrt(N x D) if N > 0. If N = 0 (zero noise), bound = D / R.**
  - sqrt(N x D) would be 0 there, and a strict `< 0` would reject every block.
  - D / R keeps the weakest defect a factor R above the bound, so detection keeps the separation margin.
  - Any later clean value must be below D / 4 to be admitted.
- The artifact records N, D, the ratio (`"inf"` when N = 0), the rule text, R, the patch md5 and M0d's CUDA SHA256. It
  is hashed.
- Part B refuses to start if the artifact's hash differs or if it says not separable. The final scorer recomputes the
  artifact and requires byte equality.

**If Part A does not separate:**
- The verdict is **NOT SEPARABLE**. Part B does not run, and the fetcher stops.
- M0e is not proposed for release, and T3 goes to Yannic.
- No other small-build rule may be tried in this session.

**Mixed-route check: threshold 2^-4, fixed by the owner. It is an engineering threshold to be measured here, not a
derived bound.** v1's rationale is withdrawn, because it was wrong in four places:
- **The arithmetic.** Even if every BF16 rounding point inside a route differed from the reference by at most one step,
  2^-7 + 2^-7 + 2^-9 = 0.0176. That exceeds 2^-6 = 0.0156; v1 claimed it was at most about 2^-6.
  - The one-step premise is itself an assumption, not a property shown for this kernel.
- **The amplification.** Cancellation in GEMM1, SiLU and GEMM2 can amplify a one-step difference by any amount. No
  "4x the derivation" margin exists.
- **The norm direction.** The statistic is D = ||out_t - ref_t|| / (sqrt(H) x the row's local route weight sum).
  - A normalized route's output has norm **at most** sqrt(H), not at least.
  - So a route with a small output has a small error and also a small signal.
  - Dropping a 0.25-weight route has no universal lower bound on D: an epsilon-dominated or zero expert output can make
    it arbitrarily small.
- **The retained 7.5e-3.** That is realprobe Q3's maximum `row_vs_oracle`, 0.007520 on L1/r3 at T128 (MEASURED,
  retained). It is a different statistic on other inputs and widths, so it supports plausibility, not transfer.

**What is therefore required here (negative controls, measured on every held-out item):**
- the clean T784 statistic must be < 2^-4 on every admitted item (else FAIL);
- each of the three mutants must reach >= 2^-4, or be rejected by the statistic itself with a recorded witness:
  - a dropped second local route;
  - weight rotation among a token's local slots;
  - expert e -> e + 16;
- a mutant below 2^-4 is FAIL. A missing or nonfinite mutant value with no witness is INVALID.

**Planted defects (doses as the gate batch):**

| defect | where | assigned statistic | valid dose |
|---|---|---|---|
| Q-expert | output, block 5, 46.5 % of elements +1 step | bias | steps in [0.8, 1.25] x 0.465 |
| K-expert / K-expert-neg | through the kernel, block 5 route weight x (1 +/- 3.8e-3) | bias | rel > 0 |
| K-scale16 | through the kernel: rebuilt bank with expert 5's down scales on the gain-argmax channel x2 for 16 k-blocks | excess | same build and rel > 0 |
| O-group16 | output, block 5 row 7, the 16-wide group at the gain argmax x2 | excess | rel > 0 |
| mixed mutants (above) | kernel inputs, T784 (main -> main -> small) | mixed statistic | measured, no claimed minimum |

- In Part A, all defects run on the small build. In Part B, every defect runs on both builds.
- A defect is **detected** iff its assigned statistic is at or above the bound for its build.
- Exactly one record per required (defect, build). A duplicate or unplanned record is INVALID.

**Hard path check (every item, and the warm-up).** The scorer recomputes everything from sealed constants. It does not
trust any producer "ok".
- **Defines:** they must be exactly one of the three scale families (LUT, PRMT, PRMT+SC6). The small build is the main
  build plus `-DOKC_WGSDAI=0`.
- **Library names:** recomputed from the defines, M0d's CUDA sha1 tag `43628f2d` and `sm90a`.
- **Assembled CUDA:** the SHA256 must be M0d's.
- **Launch sequence:** exactly production order, as in `selftest._check_blocks`:
  - 32 launches of the small build at T32;
  - then main at T1024, split as 384 / 384 / 256.

  This applies to Part A, Part B and the warm-up alike.

**Clean inventories.** Every recorded item, and the warm-up, needs both builds with 32 finite |bias| and 32 finite
excess values each. Missing values are INCOMPLETE; nonfinite values are INVALID. On admitted Part B items, every block
must be inside its build's bounds (else FAIL).

**Hook record (exactly one, in Part B; one more in the warm-up).** The hook record must show:
- the fast path;
- exactly the four native checkpoint tensors freed;
- exactly the five `_fast_moe_*` buffers;
- the rank-uniform update refusal set on the layer;
- forwards at T = 1, 8, 33, 400, each finite and bit-equal to `runner.run`.

**No dominant-disagreement witness.** v1 claimed one was kept. It was never implemented, and the claim is removed. The
probe keeps per-block statistics, mixed statistics, and the rejection witness of a rejected mutant. It keeps no
per-element disagreement record.

## 3. Warm-up, memory and timing records

**Warm-up (`01_warm`, scored):**
- Its job is plumbing: builds, caches, the first admission, the hook. It is not numerics.
- The synthetic layer goes through the full production admission:
  - the inverse twice;
  - the norm known answer;
  - the empty launches;
  - block gates on both builds;
  - the once-per-process mixed check.
- Then the real hook runs on a fresh synthetic layer.
- The real-weight thresholds would judge synthetic numerics. So in this throwaway process:
  - `SMALL_BLOCK_BOUNDS`, `MAIN_BLOCK_BOUNDS` and `MIXED_BOUND` are set to synthetic-only infinity (`WARMUP_ONLY_*`);
  - all three are restored before the process ends (small to `None`, main to (0.130, 2.70e-3), mixed to 2^-4).
- `m0e_score.py warm` requires:
  - exit 0 and a DONE record;
  - two builds;
  - thresholds before == after == the sealed values;
  - admission fast;
  - an exact path record and a complete finite clean inventory;
  - the memory and phase records;
  - a hook record as above.

  Anything else means no Part A: INCOMPLETE, never PASS.

**Memory and phase times (report, but required):**
- per item and for the warm-up: torch `max_memory_allocated`, `max_memory_reserved` and the allocated bytes at the end;
- the inverse-repack (`packing.verify_banks`) and FP64 reference (`selftest._reference`) times per call;
- the NVML sampler's CSV.

A missing memory or phase record is INCOMPLETE. No memory limit is judged: there is no prior number to judge against.
The records exist to measure the new peak and its components.

## 4. Verdicts (precedence top to bottom; `box/m0e_score.py final`)

| verdict | exit | when |
|---|---|---|
| FETCH FAILED CLOSED | 4 | the fetcher refused or aborted |
| INCOMPLETE | 3 | any of: fetch not complete; the warm-up not clean; a planned item missing, duplicated or failed; an unplanned item; a stage crash, timeout or skip; no frozen artifact; not exactly one hook record; a missing clean inventory, memory or phase record; no NVML samples; cleanup not verified |
| INVALID | 7 | any of: a path check failed; an invalid dose; a nonfinite required statistic; a duplicate or unplanned defect record; a mutant without value or witness; warm-up thresholds not restored; the artifact differs from its hash or recomputation; the run's patch md5 or CUDA is not the sealed one; Part B ran with other bounds, another artifact hash, or after a non-separable Part A |
| NOT SEPARABLE | 5 | Part A: D / N < 4 (or D = 0) for either statistic |
| FAIL | 1 | any of: a clean held-out item not admitted (a **false fallback**, from any check, either build, or an integrity stop); a clean block or the clean mixed statistic outside its bound on an admitted item; a required defect or mixed mutant not detected; the real hook or forward check failed |
| PASS (smoke) | 0 | none of the above |

- **Any false fallback goes to Yannic as written.** It never leads to a wider bound, a re-run, a re-cut or a demoted
  fixture.
- Fabricated-result fixtures: `tests/fixtures_scorer.py`. Every case from both reviews, with expected verdicts written in
  the fixture, not taken from the scorer.

## 5. After the run: the path to final bytes

The shipped pre-run patch has `SMALL_BLOCK_BOUNDS: Optional[tuple] = None`, so it rejects every layer. It must never be
presented as a runnable release. `tools/finalize_bounds.py` produces the final bytes, deterministically and locally,
after the fetch-back. It refuses unless all of these hold:
- the pre-run patch has the sealed md5;
- the artifact has the SHA256 the run printed;
- the artifact says separable;
- the artifact is bound to that patch md5 and to M0d's CUDA SHA256.

It then changes exactly the `None` line, to the artifact's exact `(bias, excess)` tuple (repr round-trips each float),
and that file's index line. It writes:
- the new `patch.diff`;
- `FINAL_IDENTITY.json`: both patch identities, the artifact hash, the bounds and the changed lines;
- `MD5SUMS`.

`tests/test_finalizer.py` checks this on a fabricated artifact, on CPU:
- the refusals;
- a one-line source diff between the trees;
- `check_patch.py` clean;
- the device-code proof still IDENTICAL.

**Evidence that carries over to the final bytes:**
- the smoke-test results. Part B ran with exactly these bounds, set at run time to the artifact's values, and the scorer
  checks they equal the artifact. `selftest` reads `SMALL_BLOCK_BOUNDS` only at call time (two uses, `grep`), so the
  run-time setting is equivalent to the literal;
- the device code, which the finalizer test proves again on the final tree;
- the patch rules.

**Evidence that does not carry over:** the CPU fixtures that rely on `None` rejecting every layer. They must be rerun on
the final tree, where layers are admitted.

## 6. Exemption: numerics only

The standing rules for timing work do not apply to this session:
- renamed A/A;
- balanced arm order;
- the P4 clock gate;
- the per-kernel nsys pass on both arms.

**Reason:**
- This session makes **no timing or speed claim** and has no second arm.
- Its verdicts are bit-level and statistical numerics on one GPU from deterministic builds (`-DOKC_DET=1`), so they do
  not depend on clocks or order.
- An nsys pass would spend box minutes without informing any verdict.
- The admission seconds and phase times are a cost report, compared with nothing.

The exemption is CLAIMED. Yannic must accept it before a start; if he does not, this packet does not run.

## 7. Time and budget

**Expected, about 9 to 12 GPU-min (CLAIMED):**

| step | seconds | basis |
|---|---|---|
| start to SSH | 63 | MEASURED, gate start 2 |
| sync, verify, pins, preflight | 30 | gate: 12 s MEASURED; M0e adds files |
| launcher | about 400 to 560 | section 1; the gate launcher took 366 s (MEASURED) with a 262 s stock warm-up that M0e drops; M0e adds the admissions, inverse passes and FP64 references |
| fetch-back and stop | 46 | MEASURED, gate start 2; `vmctl stop` itself 28.8 to 29.0 s in the last three sessions (MEASURED, `events.jsonl`) |

**Envelope.** Times are from S, the price-gate epoch before the start request, so every row is an upper bound for its
scenario. The deadlines are in `box/operator/stop_plan.py` and `tests/test_stop_plan.py` checks them (MEASURED: row
values as computed; each scenario's cloud behaviour is CLAIMED):
- the launch is permitted until S+300;
- the launcher's hard end is S+1050 (passed in);
- polls run until S+1080;
- every recovery command ends by S+1140;
- stop attempt 1 starts by S+1141 (120 s);
- attempt 2, if not STOPPED, runs by S+1270 and is cut at S+1315;
- the independent fuse fires at S+1320 (stop 180 s, then status 60 s);
- the session stops watching at S+1560.

| scenario | GPU-min |
|---|---|
| a: launcher at its hard end, recovery to its deadline, attempt 1 succeeds at the measured latency | 19.58 |
| b: attempt 1 hangs to its timeout, attempt 2 succeeds | 21.73 |
| c: both session attempts fail, or the session is dead; the fuse succeeds | 22.48 |
| d: the fuse's stop command runs to its 180 s timeout, the cloud stopping inside it | 25.00 |
| e: last fuse status read. **Not STOPPED here = `STOP_NOT_CONFIRMED`**: billing continues until Yannic stops the VM from the Nebius console | 26.00 (watching bound, not a stop guarantee) |

**Budget:**
- MEASURED: 11.72 of the 45 approved GPU-min are used.
- Worst bounded case (e): 11.72 + 26.0 = 37.72, leaving 7.28. **It fits.**
- A cloud that never honours a stop has no bound from our side. HOLD_START is restored, so nothing restarts the VM.

## 8. Data and operator

**Data:**
- Real weights live only in `/var/tmp/m0e_weights_*`. The launcher deletes them and verifies the deletion.
- Records hold statistics, positions and change counts only. They hold no weight or scale value, and no digest of one
  (`gate_lib.scale_bytes_defect`).

**Operator:** `box/operator/session.py`, derived from the gate start-2 session (`box/operator/SESSION_DIFF.md`).
- Kept:
  - detached launcher and incremental pulls;
  - elevated remote rsync for root-owned `serving/`;
  - price strictly under $3/GPU-h, within 20 s of the start;
  - HOLD_START restored;
  - one start attempt;
  - the fuse at S + 22 min.
- New: the deadlines and the bounded stop sequence above.
- The start window is read from `paths.json`. T3 sets it only after Yannic's GO, and an empty window refuses to start.

## 9. Pins

`PINS_m0e.md5` lists every input:
- this prereg, the patch, the probe, the scorer, the launcher and its starter;
- the operator session and its stop plan;
- the finalizer;
- the manifests and the patched-tree list;
- the reused pinned files: `realprobe.py`, `rp_lib.sh`, `hfrange.py`, `gate_lib.py`, the realprobe manifests, the base
  tree list.

`MD5SUMS_m0e` covers this directory except `REPORT.md` and `tests/out/`.
