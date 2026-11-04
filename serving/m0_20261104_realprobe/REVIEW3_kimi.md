# Independent round-3 delta review — M0d single-H200 realprobe

Review written 2026-11-04T13:50:21Z after `date -u`.

**Verdict: OK-WITH-RISKS. The exact v3 seal is fit to run. I found no blocker under this round's realistic-failure standard.**

R2-1 to R2-3 and RP2-S1 to RP2-S5 are closed in substance for the current producer and the outcomes this batch can plausibly emit. The remaining risks are native H200 execution, a slow download producing an INCOMPLETE prefix, and over-interpreting a clean result. None is a reason to spend another review cycle before the session.

The requested hashes and the frozen serving patch were re-asserted before and after the checks:

```text
PREREG_v3.md  8d7e20020bfc39ab6728399d2d07c846
PINS_v3.md5   a5169cd759327f8df88ae97c78febd6d
MD5SUMS_v3    f598a57a01a85d1e655b6ea40a0e7f66
patch.diff    d3dc7926f67935872d8a0234ffd25c6b
```

`md5sum -c --quiet serving/m0_20261104_realprobe/PINS_v3.md5` and `(cd serving/m0_20261104_realprobe && md5sum -c --quiet MD5SUMS_v3)` both passed. No serving patch or runtime input was changed.

`RP` below means `serving/m0_20261104_realprobe`; `M` means `serving/m0_20261103/out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py`. **MEASURED** means source inspection or a local CPU reproduction here; **CLAIMED** identifies a native trigger or estimate not measured here.

## Reproduced checks

**MEASURED (local CPU/source only):**

```text
python3 -B -I RP/tests/reviewers2/realprobe_kimi_r2_must_fail.py
  NEW_MUST_FAIL 12/12 behaved as required; 0 fail-open
  The positive control exited 0; every contradictory/wrong-arm mutation exited 1.

.venv/bin/python -B -I RP/tests/control_from_producer.py --variant clean \
  --out /tmp/rp_review3_kimi_control
  All seven stage builders returned 0; fresh tree: REALPROBE NO BLOCKER; COMPLETE, exit 0.

python3 -B -I /tmp/rp_review3_kimi_sol_probes.py
  SOL_R2_PROBES 10/10 OK
  Positive control + eight independent RP2-S1 evidence mutations rejected;
  RP2-S4 stock-only nonfinite accepted as exit 0 with STOCK NONFINITE named.

.venv/bin/python -B -I RP/tests/control_from_producer.py --variant prmt_l2_l31  --out /tmp/rp_review3_kimi_prmt
.venv/bin/python -B -I RP/tests/control_from_producer.py --variant conditional_l31 --out /tmp/rp_review3_kimi_conditional
.venv/bin/python -B -I RP/tests/control_from_producer.py --variant certain_l2     --out /tmp/rp_review3_kimi_certain
.venv/bin/python -B -I RP/tests/control_from_producer.py --variant forced_l59     --out /tmp/rp_review3_kimi_forced
  Respectively: exit 0 with the second key retained; exit 0 with eight CONDITIONAL reports;
  exit 1 with eight certain-B3 reports; exit 0 with eight forced-full-sweep reports.

python3 -B -I -c '... import tests/docker_cleanup_real.py; OUT=/tmp/rp_review3_kimi_docker; main() ...'
  DOCKER_REAL 8/8 OK; every created container removed and checked with the daemon.

bash RP/tests/judge_image_cpu.sh
  JUDGE_IMAGE_CPU 28/28 OK
```

The positive control is genuinely producer-generated, not a hand-filled schema: `tests/control_from_producer.py:427-441` invokes the real `stage_q5rank`/parent finalizer, stock warm-up, Q1, Q3, Q2, Q4 and non-root stage paths. Its hook calls the frozen module's `prepare_layer` (`tests/control_from_producer.py:168-177`), and Q1 uses the real seeding, item, hook and replay functions. The arithmetic, CUDA kernel, stock kernel, NVML and cleanup are explicitly named stand-ins (`tests/control_from_producer.py:14-23`); I do not treat their numbers as H200 evidence.

An earlier judge-image invocation was discarded because another review's cleanup emptied its mounted work directory, exactly as T3 later reported. It is not evidence for or against the batch. The fresh invocation above used a new work directory and passed 28/28. MemAvailable before that run was **17,315,872 kB MEASURED**. The Docker tests used the existing judge image with `--pull=never`, no network and no GPU.

## Findings, ranked by severity

### R3-1 — MEDIUM residual session risk, not a blocker: slow download can leave only a diagnostic prefix

**MEASURED arithmetic; CLAIMED native trigger.** The plan contains 28,991,029,248 B of Q1 expert slices and 306,343,936 B of Q1-small/front-end data (`manifest/fetch_plan.json:29-49`). Each sampled layer has 7,247,757,312 B of expert slices, or 905,969,664 B per rank. At decimal 35 MB/s, Q1 plus front-end bytes take **837.07 s = 13.95 min**; the full 40,572,465,152 B plan takes **19.32 min**. At 30 MB/s those figures are 16.28 and 22.54 min; at 20 MB/s, 24.41 and 33.81 min. Thus the approximately 35 MB/s statement in `PREREG_v3.md:88-93` is reasonable as an approximate Q1 threshold, not a completeness guarantee.

**Realistic failure scenario (CLAIMED):** the VM's actual mirror throughput is below the required rate, or resets consume the margin. Layer 59 is then absent when Q1/Q3 need it. The run returns INCOMPLETE rather than NO BLOCKER; the session still supplies Q5 and the fetched prefix, but not a first-check clearance.

This is fail-closed behavior, not a validator defect. A direct mutation with all eight layer-59 Q1 items and Q3 items NO DATA returned **exit 3, no INVALID**, with the missing items named. The fetch and stage orders are both 1, 2, 31, 59 (`manifest/fetch_plan.json:16-21`; `box/realprobe.py:61,936`), so the wide-range layer-59 scale census is also the most exposed to a slow transfer.

**Decision recommendation (one line):** **Do not treat “layer 1 clean but layer 59 not fetched” as clear for the first check; the prereg already settles this—INCOMPLETE is diagnostic, not a pass (`PREREG_v2.md:84-86,171-174`, inherited by v3)—so no new post-data choice is needed.**

### R3-2 — MEDIUM residual native risk, not a blocker: eight-rank memory and cold-build behavior remain unmeasured

**MEASURED source arithmetic; CLAIMED actual headroom.** The documented per-rank estimate is 4.48 GiB; eight ranks plus the parent's approximately 0.6 GiB context total **36.44 GiB**. The pre-race gate requires 48 GiB free (`box/realprobe.py:471,718-724`), leaving **11.56 GiB estimated margin**. The parent generates the full board once but retains only 32-expert slices (`serving/m0_20261103/box/m0_box.py:439-451`), and each rank loads one such slice (`box/realprobe.py:474-510`). NVML polling is 250 ms and at least one sample plus a nondecreasing peak is required (`box/realprobe.py:586-612`; `box/rp_summary.py:257-268`).

**Realistic failure scenario (CLAIMED):** eight default compiler instances, CUDA contexts and FP64 self-test transients exceed the estimate, or the 250 ms sampler misses a transient peak. An OOM/not-fast rank or absent peak is INCOMPLETE, never a clean pass (`box/rp_summary.py:214-230,257-268`); a non-OOM default-build failure is B6. The first native run can therefore consume the session without answering Q5, but it cannot silently qualify an unobserved eight-rank build.

### R3-3 — LOW interpretation risk, not a blocker: COMPLETE is scoped evidence, not a prediction of judge success

**MEASURED document/source; CLAIMED consequence only if a reader ignores those limits.** Q3 still uses proxy streams and native PyTorch routing rather than serving's JIT routing. The FP32-pre-norm/BF16-output ordering is now correct (`box/realprobe.py:1007-1015`; serving boundary `kernels/ops/muse_spark_v12/fused_norm_residual.py:258-266`), but approximate-sigmoid, ordered-sum and division differences are expressly retained (`PREREG_v3.md:95-107`). Q1 samples only four layers, Q2 samples scale bytes only where fetched, Q4 uses synthetic weights, and Q5 does not establish the judge's UID/mounts/CPU quota.

**Realistic failure scenario (CLAIMED):** a reader interprets exit 0 as “the first serve check will pass,” or Q3's gap/A/A as exact-token agreement. The document forbids both: Q3 is never a go/no-go, agreement or token-flip estimate and has no threshold (`PREREG_v2.md:92-98`, inherited); the batch itself authorizes nothing (`PREREG_v2.md:171-174`). T3/Yannic must preserve that reading in the result summary.

## Closure of the round-2 findings

| finding | round-3 disposition and evidence |
|---|---|
| **Kimi R2-1** | **Closed in substance.** Exact arm identities, shapes and frozen define tuples are enforced; Q1/Q2/Q3/Q4/Q5 producer verdicts and aggregates are re-derived (`box/rp_summary.py:201-268,341-463,470-564,574-761`). My complete-control set is 12/12 must-FAIL with no fail-open. |
| **Kimi R2-2** | **Closed.** Q3 now normalizes the FP32 stream and rounds once to BF16 afterward (`box/realprobe.py:1007-1015`). The real SGLang front-end test passed at T1/8/32/256 in both families. Remaining native-versus-JIT differences are disclosed and Q3 remains report-only. |
| **Kimi R2-3** | **Closed.** The watchdog is armed at `box/run_realprobe.sh:35-45`, before pins at line 50 and all result/tree/scratch creation. Only argument parsing and sourcing `rp_lib.sh` precede it. Real-Docker S3 fired and cleaned before HARD_END. |
| **Sol RP2-S1** | **Closed in substance.** Missing Q3 oracle/density/isolation fields, one-rank sums, false Q1 log identity/mode, missing Q2 refusals, unobserved Q5 race/peak, failed Q4 soak path and hidden synced maxima all rejected in the independent 10/10 probe. Required fields and derivations are at `box/rp_summary.py:315-338,470-514,602-637,681-761`. |
| **Sol RP2-S2** | **Closed.** Cleanup attempts removal by name regardless of listing success, then independently verifies daemon absence and scratch absence (`box/run_realprobe.sh:124-169`). Unverified cleanup exits 6 and leaves the watchdog armed (`:239-252`; `box/rp_lib.sh:147-182`). The real-daemon suite passed normal, hung-stage, watchdog and unverified cases. |
| **Sol RP2-S3** | **Closed.** Q1 processes serving order and retains every FAST define key per rank (`box/realprobe.py:902-973`); the validator independently re-derives those seeds (`box/rp_summary.py:446-463`). This matches frozen `_prepare`: full only when the key is absent, add it after a passing full sweep (`M:4149-4153`). See the outcome matrix below. |
| **Sol RP2-S4** | **Closed.** Stock-relative metrics may be NaN where a stock arm is nonfinite; M0d nonfinite remains B2 (`box/rp_summary.py:499-514`). The producer-shaped stock-NaN case exits 0 and names STOCK NONFINITE. |
| **Sol RP2-S5** | **Closed.** Completion is checked before either watchdog signal (`box/rp_lib.sh:147-159`); signals require PID plus kernel start time (`:76-96`), descendants are traversed, and the fetcher writes its own PID/start pair (`box/hfrange.py:590-591`). Real-Docker identity tests passed without signalling the victim. |

## Q1 fidelity and all admission outcomes

**MEASURED with the frozen `_prepare` where possible.** The clean control runs layer 1 full and layers 2/31/59 short. The producer variants establish the important branches without merely hand-editing a verdict:

| variant | observed Q1 flow and validator result |
|---|---|
| clean | L1 SC6/full FAST; L2/L31/L59 SC6/short FAST; exit 0 |
| `prmt_l2_l31` | L2 caches a new PRMT key with a full sweep; L31 reuses it short; L59 reuses SC6 short; exit 0 |
| `conditional_l31` | a new L31 PRMT key fails only full-sweep gates; eight CONDITIONAL reports, no B3; exit 0 |
| `certain_l2` | L2 has complete sampled history and fails its full sweep; eight certain-B3 blockers; exit 1 |
| `forced_l59` | L59 passes serving's short sweep but fails the forced full sweep; eight report-only notices; exit 0 |

The CONDITIONAL rule does not drop any certain fallback: OOM, a guard/build/latch reason, layer 1, a short-sweep failure, a later-layer gate failure shared by both sweeps, or complete history is B3; only a new key on L31/L59 whose short gates pass and whose failures are full-only, with unsampled history, is CONDITIONAL (`box/rp_summary.py:376-400`). If the recomputation needed to distinguish those cases is absent, the result is INCOMPLETE.

I also ran the real Q1 stage with L1 NO DATA on one rank and a planted L2 full-only failure. NO DATA does not enter the per-rank `done` map—the relevant `continue` occurs before it is updated (`box/realprobe.py:944-951`). L2 therefore had `history.complete=false`; the result was CONDITIONAL and overall exit 3, not a false certain B3.

### Real scale bytes, norm gains and EP offsets

Nothing in these real-weight features is, by itself, on an inevitable INVALID path:

- **Scale bytes:** build identity is re-derived from the raw byte counts and exact frozen define tuples (`box/rp_summary.py:358-366,401-408`). SC6 and second-key PRMT flows are producer-tested above. A FAST LUT item is B4, and Q3 independently checks its build on the same slices (`box/rp_summary.py:405-406,541-544`). Plain PRMT is report-only, not an automatic failure.
- **Norm gains:** a FAST item must have exact effective gain and eps (`box/rp_summary.py:409-411`); a real gain refusal is a true B3 fallback, not a schema accident. The real-SGLang Q2 integration planted gain 258 and produced refusal on all eight ranks with no INVALID (fresh J13/J19). A zero global scale likewise produced the intended rank-specific B3 (J12/J19).
- **EP offsets:** rank tensors are sliced at `32*r` (`box/realprobe.py:806-813`), the real class receives the same offset (`:268-284`), and fresh J4 verified offset 96 and its expert map. The producer control exercises all eight offsets; Q1 key history is per rank, so one rank's build cannot contaminate another's.

The paths still exercised for the first time on the H200 are the actual CUDA bank packing/self-tests/oracles, stock Marlin, and CUDA split-router/GEMM execution. Their ordinary failures are retained as item/stage ERROR, FALLBACK, OOM or INVALID according to the evidence; I found no clean native schema mismatch that must waste the run. Native execution remains the central unverified item, not a reason inferred from the stand-ins to block it.

## What a clean result may say: Q1–Q5

- **Q1:** all 32 sampled layer/rank records are present; every FAST item has finite serving-gate recomputation and forwards, every CONDITIONAL item has its rebuilt full recomputation, and no certain serving fallback or LUT is present. CONDITIONAL full-only failures, plain PRMT and forced-full-only failures may still be named report-only. Thus “clean Q1” means **no certain blocker in the sampled admission flow**, not that every sampled item necessarily used the fast path and not that unsampled history is known.
- **Q2:** all 60 small-tensor layer records are measured for overall COMPLETE; headers, exclusion, eps, eight rank guards and norm exactness pass, and no sampled scale byte selects LUT. Scale-byte coverage can still be explicitly UNCOVERED outside the fetched/Q1 census. Clean Q2 is not a census of every expert byte.
- **Q3:** all 32 ranks have 46 cases and every full layer has 44 eight-rank sums, with finite M0d and no prepare fallback/LUT/crash. **It does not mean the numeric gaps are good.** There is deliberately no numerics threshold, and stock-only nonfinite can remain report-only. Q3 cannot be used as an agreement or token-flip estimate.
- **Q4:** all 322 synthetic cases and 28 soaks are present; frozen arm/path gates, qualification bounds, per-configuration medians, finite stock A/A and queued/synced bit-exactness pass. Missing cases/soaks are INCOMPLETE. This is qualification-scope evidence, not real-activation or full-model evidence.
- **Q5:** all eight ranks reached the barrier and ended FAST with the frozen SC6 pair, four finite forwards each, no build failure/latch, a passed memory gate and a measured NVML peak. OOM, not-fast without a build failure or no peak is INCOMPLETE; non-OOM build/crash/missing rank is B6. Libraries outside the default root and the non-root outcome are report-only, so those caveats must survive into any human summary.

I found no numeric threshold, mirror retry, case selection or Q3 criterion left to choose after seeing data. Q2's sample is fixed as what arrived, and INCOMPLETE/FETCH/BLOCKER/INVALID precedence is predeclared. The remaining choice is intentionally human: how T3/Yannic weigh named CONDITIONAL/report-only facts and whether to authorize the first check. A clean batch does not make that choice automatic.

## What I could not verify

No native sm_90a M0d or Marlin kernel, cold eight-rank build, real-weight self-test, Q3/Q4 numeric result, CUDA-graph soak, stock JIT, non-root build or NVML peak ran here. Actual H200 download throughput/reset rate, coincident native memory, complete wall time/cost, operator price/one-start/VM-stop compliance, and real Docker behavior on the VM remain unverified. Real activations, the other 56 layer preparations, unsampled scale outliers, whole-model/mixed-rank latches, layers 0/61, TP8/EP8 collectives, DFlash acceptance, exact-token agreement, TTFT, throughput, and the judge's UID/mounts/CPU quota remain outside this batch's established scope.

No VM, box, `okc`, install, child agent, git write, external network request or token use was used. All reviewer-owned jobs completed. Temporary controls, scripts and receipts were removed, including the invalidated fixture's root-owned work directory; no test container remains. The only repository file written by this review is `REVIEW3_kimi.md`.
