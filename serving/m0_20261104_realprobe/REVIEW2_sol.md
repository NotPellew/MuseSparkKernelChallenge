# Sol delta review, round 2

**Verdict: BLOCKED.** Written 2026-11-04 11:51 UTC, after `date -u`. The batch still admits missing/contradictory evidence as COMPLETE; cleanup can declare success with a live Docker container; the claimed serving-admission equivalence has a concrete false-blocker case. These are defects in the probe, not demonstrated defects in frozen M0d. Accepted operator duties and the accepted range-integrity limit are not grounds for this verdict.

`RP` below means `serving/m0_20261104_realprobe/`; `M` means `serving/m0_20261103/out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py`; `B` means `serving/m0_20261103/box/m0_box.py`. File:line references are to the reviewed, sealed versions. **MEASURED** means source/CPU/retained-file inspection or a reproduction here; **CLAIMED** identifies a native trigger or estimate that was not measured.

Only this repository file was written. Test scripts, trees and logs are under `/tmp`; the existing image fixture also uses its disposable `/var/tmp` work directory. No VM, box, GPU, okc, Git command, install, child agent, external network request, token read/use, or secret output. All local Docker runs used `--pull=never --network none`, CUDA hidden, and CPU/memory limits. MemAvailable before the image fixture was **18,459,768 kB MEASURED**.

## Findings, ranked by severity

### RP2-S1 — HIGH / BLOCKER: COMPLETE still accepts unanswered questions and contradictory raw evidence

**MEASURED.** `RP/box/rp_summary.py:415` checks only three stock-comparison metrics, three A/A metrics and four nonfinite counts for Q3. Its 46-key/44-key checks at `:460,482` do not require the additional measurements promised in `RP/PREREG_v2.md:96-98`: oracle comparisons on R T1/8/32/128/256 and isolation, isolation worst-expert comparison/A/A, or route counts. Eight-rank sums are not checked for `ranks == [0,...,7]`.

Other surviving holes:

- Q1 `rp_summary.py:349-351,393` trusts `admission_expected` and `replay_matches_module_log`; it does not derive mode from recorded keys or compare the actual logged/recomputed strings. A later PRMT layer marked short after an SC6 layer 1 passes. A completely different `selftest_logged` string with the boolean True also passes.
- Q2 `:551` uses `.get("refusal")`, equating an absent guard result with an observed successful guard. Removing **all 480 refusal fields** still passes.
- Q5 `:244-250` accepts a numeric `peak_used_gib` without checking polling samples. A record claiming `samples=0`, a refused free-memory amount, and only one ready rank still passes. Thus a baseline value with a failed polling thread can be labelled a measured eight-rank peak; see the polling exception suppression at `realprobe.py:558-564`.
- Q4 `rp_summary.py:656-698` ignores `soak_prepares`, the overall `verdict`, `soak_complete`, and the synced-control raw maxima. A failed soak prepare hidden behind good per-run records passes. Setting `synced_vs_oracle_max=1.0` and `synced_spread_max=1.0` while leaving `synced_fail=[]` also passes, although `B:1488-1506` requires synced controls within the oracle/spread bounds. This is still trust in a producer failure aggregate.

**Reproduction:**

```bash
python3 -B -I /tmp/realprobe_review2_sol_delta.py
```

Output: `/tmp/realprobe_review2_sol_delta.log`; trees: `/tmp/realprobe_review2_sol_delta_bqj6l8jb/`. The baseline exits **0**, as do eight independent mutations: missing Q3 oracle/density/isolation measurements; one-rank “eight-rank” sums; false Q1 log identity; wrong Q1 mode/key relationship; missing Q2 guard outcomes; unobserved Q5 race/peak; failed Q4 soak path; and hidden failing synced-control maxima.

The independent baseline enriches the supplied control with the missing Q3 metrics, actual sum-rank lists, consistent Q1 strings/keys, Q5 barrier/gate/sample observations, and Q4 synced maxima/soak prepare records **before** removing or contradicting them. This avoids relying solely on rejection/acceptance of round 1's partial control. These are synthetic evidence-validator tests, not a claim that the normal producer has emitted each corrupted tree on an H200.

**Concrete consequence:** a truncated schema or stale producer boolean can leave a requested measurement unanswered, or hide a raw soak failure, while `REPORT.md` says COMPLETE. This violates the explicit missing/contradictory-evidence policy at `PREREG_v2.md:74-78`.

**Fix:** require the promised case-specific fields and explicit nullable guard outcomes; validate sum contributors, observed barrier/peak samples, mode/key relationships and strings; rederive synced bounds and all path gates. Cross-check producer aggregates without treating them as raw observations. Add isolated mutations to a control that includes those fields.

### RP2-S2 — HIGH / BLOCKER: cleanup can mark completion while a real container remains running

**MEASURED.** `RP/box/run_realprobe.sh:117-121` attempts `docker rm -f` only when a preceding `docker ps` returns a nonempty ID. A daemon/listing timeout produces empty output, skipping removal. `:127` nevertheless touches `.cleanup_done`. `RP/box/rp_lib.sh:82` then suppresses watchdog removal. Scratch deletion failure likewise does not prevent the marker (`run_realprobe.sh:114-127`). Normal completion kills the watchdog at `:203`; the summary never checks container removal or `scratch_removed.txt` (`rp_summary.py:852-881`).

**Reproduced against the real local Docker daemon**, with only the `ps` call replaced by a sleeping wrapper; the container itself was real, CPU-only and disposable:

```bash
python3 -B -I /tmp/realprobe_review2_sol_docker.py
```

`/tmp/realprobe_review2_sol_docker.log` reports:

```text
EXEC_TIMEOUT rc 124 IN_CONTAINER_SLEEP_60_SURVIVED True
CLEANUP rc 0 wall_s 6.04 stdout CLEANUP_DONE=yes SCRATCH_PRESENT=no
REAL_CONTAINER_STILL_RUNNING true
```

This also demonstrates why killing a Docker CLI is insufficient: an in-container `sleep 60` survived its client's timeout. The test script explicitly removed the surviving container in `finally`; it was not left running.

**Concrete native scenario (CLAIMED trigger):** Docker's listing request stalls during cleanup. The launcher finishes on time but leaves its `sleep infinity` container and possibly detached exec/build work alive. The marker prevents the advertised watchdog fallback. If scratch deletion fails, its marker is equally unsound. An operator VM-stop fuse remains necessary and accepted, but it does not make the launcher's claim “container and scratch removed by HARD_END” true.

**Fix:** attempt bounded removal by the known unique container name even when listing fails; verify absence and scratch deletion before marking cleanup successful. Preserve explicit failure receipts and a nonzero launcher outcome. Leave watchdog fallback armed when cleanup is unresolved. The stub tests establish elapsed time, not daemon-side termination.

### RP2-S3 — MEDIUM / FALSE BLOCKER: reseeding only layer 1's key does not reproduce serving's persistent cache

**MEASURED source/policy reproduction.** `M:4150-4153` caches **every** successfully full-tested define key. `RP/box/realprobe.py:820-824,893-916` clears the cache for each item and restores **only layer 1's key**, even after another sampled layer has passed a different full-tested key. Sampling order is 1,59,2,31 rather than serving's increasing layer order. `PREREG_v2.md:124-127` calls this “exactly as serving”; that claim is too strong.

Concrete allowed scenario: layer 1 uses SC6 and passes; layer 2 uses plain PRMT and passes its full sweep; layer 31 uses the same PRMT pair, passes short gates, but fails a full-only T1/pooled gate. Serving caches PRMT at layer 2 and admits layer 31 with the short sweep. Q1 restores only SC6, runs layer 31 full, falls back, and `rp_summary.py:340-345` declares **B3 serving-mode fallback**. Plain PRMT is explicitly report-only/allowed (`PREREG_v2.md:88-89`), so this is not an already accepted LUT blocker. No unsampled-layer premise is needed.

```bash
python3 -B -I /tmp/realprobe_review2_sol_admission.py
```

The script executes the frozen module's actual `_prepare` function extracted by AST, with CPU stand-ins for weights/kernel/metrics and one planted full-only failure:

```text
SERVING_PERSISTENT_CACHE [(1, 'FAST'), (2, 'FAST'), (31, 'FAST')] SWEEPS [(1, True), (2, True), (31, False)]
Q1_RESEED_LAYER1_ONLY [(1, 'FAST'), (2, 'FAST'), (31, 'FALLBACK')] SWEEPS [(1, True), (2, True), (31, True)]
```

The policy difference is MEASURED; whether these real checkpoint slices exhibit that full-only failure is UNKNOWN. The supplied CPU test covers same-build SC6 and an uncached layer-1 failure; it does not cover a second successful define key.

**Fix:** retain observed per-rank key sets through sampled layers in serving order. Where unsampled history is unknown, label a stricter full-only failure conditional/report-only unless short serving gates also fail; do not call it a certain serving fallback. The existing whole-model coverage limit remains accepted.

### RP2-S4 — MEDIUM / FALSE BLOCKER: report-only stock nonfinite becomes INVALID

**MEASURED.** `PREREG_v2.md:89` makes stock nonfinite report-only. However `rp_summary.py:417-419,464-467` requires finite stock-relative and stock-A/A distances **before** inspecting stock nonfinite counters at `:471-473`. Actual `cmp_case` computes those distances from stock tensors (`realprobe.py:1003-1009`), so a stock NaN normally makes them NaN too.

The `q3_stock_nonfinite_reportonly` mutation in `/tmp/realprobe_review2_sol_delta.py` has finite M0d, one nonfinite stock element, and the resulting NaN comparator metrics. It exits **1 / INVALID**, with no M0d blocker, and also spuriously invalidates the layer's sum eligibility. This tests the reachable metric shape, unlike a fixture that changes only the stock nonfinite count while retaining finite distances.

**Consequence (CLAIMED native trigger):** stock-only bad output causes the first-check stop even when M0d is fine, contrary to the chosen policy. If unavailable comparison metrics should instead mean INCOMPLETE, pre-register that explicitly; do not silently turn them into a M0d decision blocker. Nonfinite M0d must remain B2.

### RP2-S5 — MEDIUM / watchdog collateral risk: completion is checked after TERM, and PIDs are not identity-bound

**MEASURED.** `rp_lib.sh:75-77` sends TERM at STAGE_END before consulting `.cleanup_done` at `:82`. The watchdog is stopped only on the normal path (`run_realprobe.sh:203`), not by EXIT cleanup. After an early abnormal exit with completed cleanup it can sleep until STAGE_END and signal a reused launcher PID. `stop_fetcher` also repeatedly signals the old numeric PID file without checking process identity (`run_realprobe.sh:97-105`), including after fetch completed or the explicit Q2 stop.

The Docker reproduction above creates a completion marker and supplies a separate disposable test process as the watchdog target. It reports `COMPLETED_CLEANUP_WATCHDOG_VICTIM_RC -15 WATCHDOG_RC 0`: completion does not prevent TERM. **Actual PID reuse was not induced**; killing an unrelated future process is the CLAIMED consequence of the stale-PID path.

**Fix:** check completed verified cleanup before any signal; cancel/reap watchdogs on terminal paths; bind signals to live owned process identities/process groups, and clear/reap completed fetcher state. `pgrep -P` at `rp_lib.sh:85-87` also lists immediate children only, not the descendant tree advertised in its comment.

## Round-1 disposition

| Finding | Round-2 disposition and evidence |
|---|---|
| Sol RP-S1 | **Partially fixed, not closed.** Exact main key inventories and most numeric gates now enforced (`rp_summary.py:169-188,319-698`); remaining unanswered/contradictory evidence passes in RP2-S1. |
| Sol RP-S2 | **Closed for the reported defect.** stockwarm is REQUIRED (`:32`), stage errors enforced (`:146-166`), whole logs scanned (`:93-111`). Both old illegal-access and early-long-log mutations reject. |
| Sol RP-S3 | **Partially fixed, not closed.** Stage/command clipping and an independent watchdog exist (`rp_lib.sh:11-21,33-67,70-97`); daemon cleanup/completion is unsound, RP2-S2/S5. |
| Sol RP-S4 | **Original producer-consistent OOM pass closed.** Q5 not-fast/OOM becomes INCOMPLETE (`rp_summary.py:207-221`); rank-sized data is generated once (`realprobe.py:460-495`; `B:446-450` takes the 32-expert slice). 48 GiB gate and NVML polling exist (`realprobe.py:543-571,674-695`). Native peak remains unmeasured; summary observation checks need RP2-S1. |
| Sol RP-S5 | **Router/input mismatch corrected; proxy limit retained.** Actual class, split rule and GEMM dispatcher used (`realprobe.py:929-990`); native routing is mathematical rather than bitwise equivalence, below. Q3 decision restriction is explicit. |
| Sol RP-S6 | **Closed for application-read body cap.** Errors/200 bodies are closed without reads (`hfrange.py:275-282`); successful reads reserve first and are length-clipped (`:259,307`). Old over-read no longer reproduces; A20 verifies no error-body read. This does not count TLS/headers/kernel buffering as body bytes. |
| Sol RP-S7 | **Mitigated, accepted UNKNOWN retained.** Last-stage non-root control added (`run_realprobe.sh:166,195`; `realprobe.py:574-601`); it does not establish the judge's UID/mounts/CPU quota. |
| Kimi R1 | **Partially fixed, not closed**, same as RP-S1/S2 and RP2-S1. |
| Kimi R2 | **Corrected within the newly explicit proxy scope**, same as RP-S5. |
| Kimi R3 | Layer 1 added on all eight ranks; forced-full later-layer margins separated from serving gates (`realprobe.py:831-848`, `rp_summary.py:379-392`). **Not fully closed:** second-key cache scenario RP2-S3; other 56 preparations/full-model history remain expressly uncovered. |
| Kimi R4 | **Mitigated, not native qualification.** Corrected Q5 allocation pattern, memory gate/barrier and non-root control; real eight-rank peak, root-cache race and default compiler load still require H200. |
| Kimi R5 | **Accepted limit, not re-raised:** per-request HTTPS content-address headers, no independent range-content hash (`PREREG_v2.md:165-167`). No token used to re-fetch the official listing. |
| Kimi R6 | Price/start/stop/fuse remain accepted operator duties (`PREREG_v2.md:168-169`). Sealed 45e9 cap is consistent; launcher teardown claims still fail RP2-S2, independently of those accepted duties. |

## Regression tests: what their success establishes

**MEASURED:** `python3 -B -I RP/tests/reviewers_regress.py` passes **42/42** (`/tmp/realprobe_review2_sol_regress.log`), including the verbatim old scripts. I also reapplied all part-1 mutations and retained every blocker/invalid/incomplete reason:

```bash
python3 -B -I /tmp/realprobe_review2_sol_mutation_audit.py
```

Full reasons: `/tmp/realprobe_review2_sol_mutation_audit.jsonl`. None of the old must-reject mutations now returns 0. Most reject for their intended inventory/numeric/stage reason. **Not every mutation isolates its named defect:**

- `Sol q1_wrong_det_defines` is rejected at build/byte consistency before the DET defines check (`reviewers_regress.py:69`; `rp_summary.py:353-356`).
- `Sol q2_raw_guard_refusal` replaces all eight records with one, so the validator rejects seven missing ranks and never examines the planted refusal (`reviewers_regress.py:71`; `rp_summary.py:547-550`). The separate fixture at `fixtures_cpu.py:659` keeps the ranks and does test a raw refusal.
- Kimi's Q5-OOM rank mutation leaves the parent PASS and is INVALID for that contradiction; the producer-consistent OOM mutation correctly returns **3**. All-stock Q5 correctly changed from round-1 report-only to **3**, per the accepted new policy.
- Combined mutations test combined rejection, not every individual omitted field/failed metric. The runner asserts only nonzero (`reviewers_regress.py:47`); unlike `fixtures_cpu.py:592-597`, it does not assert the reason/category.

The new positive control has the **correct counts**, but is **not genuinely complete evidence**: `fixtures_cpu.py:453-458,486-489` lacks Q3 oracle/isolation details and sum contributor lists; `:441-447` lacks logged Q1 strings/keys; `:478-482` lacks observed Q5 barrier/gate/poll samples. RP2-S1 addresses these concrete omissions. Rejection of the old, already-invalid control alone would indeed prove little; that author's warning is correct.

`python3 -B -I RP/tests/fixtures_cpu.py` passes **104/104**, no `--live` (`/tmp/realprobe_review2_sol_fixtures.log`). The watchdog/cleanup cases D5/D6 pass their elapsed-time assertions. D5's Docker stub returns a fake ID immediately for `ps` (`fixtures_cpu.py:740`); D6 checks duration rather than container absence. Neither covers RP2-S2's real-container survivor.

`bash RP/tests/judge_image_cpu.sh` passes **28/28**, exit 0 (`/tmp/realprobe_review2_sol_judge.log`), with its documented kernel/build/hardware stand-ins. It verifies the real class/hook and conditional admission plumbing, not sm_90a execution or native numerics/build/memory. Its temporary tree/work directory and containers were cleaned by the script.

## Inventory, admission, Q3 and runtime answers

**MEASURED inventory:** summary constants `rp_summary.py:37-64,598-604` agree with producer constants/loops (`realprobe.py:55-69,877-883,1048-1053,1148-1155,1200-1236,1300-1307,1355-1368`) and frozen self-test sizes (`M:3602-3605,4089-4118`): **4 layers x 8 ranks = 32; 19 full gates; 46 Q3 cases/rank; 44 sums/layer; 60 x 8 = 480 guards; 322 Q4 cases; 28 soaks**. The 322 arithmetic is 23 groups x 14 widths; the groups include eight uniform-board offsets, not merely one. No width/hash mismatch was found that makes a correct producer inevitably fail. This is source/inventory evidence, not a successful full native record.

**Admission:** for one previously successful define pair, layer-1 full and later short is the module's policy. If layer 1's ordinary self-test fails without caching/latching, retrying full on the next layer is correct (`M:4150-4153`; `realprobe.py:893-898`). Clearing `_GIVE_UP` per item intentionally does not model global latch propagation; layer-1 failure already makes the batch nonpassing. Layer-1 NO DATA cannot be rescued by assumed SC6 seeds: its missing items remain INCOMPLETE (`rp_summary.py:403-407`). The all-SC6 and uncached-fallback CPU tests do not establish general persistent-cache equivalence; RP2-S3 supplies the counterexample. B3 does not directly gate a forced full-only replay failure on an actually short-admitted layer; those are correctly named report-only at `rp_summary.py:390-392`.

**Q3 front end:** it now uses BF16 pre-FFN output, real `MuseSpark1xRouter`, `_use_split_bf16_router` and `bf16_gemm_dispatch` (`realprobe.py:953-989`). Serving hardcodes `router_in_fp32=True` (`serving/sglang/python/sglang/srt/models/muse_spark.py:543`), making the omitted runtime boolean in this specific probe immaterial; its width/dtype predicate otherwise agrees with `muse_spark.py:815-869`. The boundary reference casts its BF16 output for the router (`.../kernels/ops/muse_spark_v12/fused_norm_residual.py:265`).

`forward_native` implements the same sigmoid/bias/top-8/unbiased-renormalization formula (`.../fused_muse_spark_routing.py:949-988`). It is **not established bit-equivalent**, with differences beyond exact tie ordering: PyTorch sigmoid/sum and `(score / sum) * scale` versus JIT's explicit approximate sigmoid, ordered sum, `score * div_full(scale,sum)` (`.../kernels/jit/csrc/muse_spark_v12/routing.cuh:36-46,254-266`). Near-boundary rounding can affect selection and weights. No native comparison was run. The phrase “same math” is defensible as a formula, not an exact-route guarantee. `PREREG_v2.md:94-98` expressly prevents Q3 gap/A/A values from deciding the first check; its only decision exceptions are B1-B4. Those exceptions and evidence-completeness enforcement still exist in code, appropriately; RP2-S4 is a policy mismatch within them.

**Runtime/resources:** source now generates the full synthetic weights once, retains rank-sized slices, gates >=48 GiB free before launching ranks, and waits for ready files before GO (`realprobe.py:460-495,674-695`). A rank early exit releases GO early but leaves a failing/missing rank, which cannot legitimately qualify all eight. The **~37 GiB eight-rank peak is CLAIMED**, not an upper bound or measurement; context/oracle/build memory and polling resolution remain native unknowns. Polling is 250 ms, so even a healthy sampler measures sampled peak, not a guaranteed instantaneous maximum.

`q5nonroot` is last, a fresh process with host UID/GID and HOME=/nonexistent; it cannot contaminate a later GPU stage because there is none (`run_realprobe.sh:166,195`). If the host operator is root it is not a non-root test. Its stage state is report-only (`rp_summary.py:151-153`), but **illegal/CUDA-error log text still becomes B1** through the unconditional whole-log scan at `:165-166`, including this control. That follows the literal “any stage log” B1 rule; therefore do not promise that every possible non-root outcome is report-only. No native non-root build/permission test was run here. Bounded cleanup and Docker's client/daemon distinction are covered in RP2-S2/S5.

**MEASURED plan:** 2,241 unique items; **40,572,465,152 B**, including **28,991,029,248 B** Q1 expert slices and **306,286,592 B** front-end data; cap **45,000,000,000 B**. Manifest/tensor-map hashes recompute. `hfrange.py:259,307,337` reserves/clips/releases body reads; resume retains already-read data (`:339-360`). Headroom is **4,427,534,848 B**; it is not an allowance to fetch the full model. Disk preflight requires 50 GB scratch and 5 GB repo/tmp (`run_realprobe.sh:57-62`); the executor separately requires plan plus 2 GiB (`hfrange.py:533-535`).

**Time is conditional, not guaranteed complete:** a 30 MB/s transfer needs at least **~977 s** for the Q1/front-end prefix, before protocol overhead; the claimed 3-3.5 minute Q5 overlap plus Q1's 600-second internal allowance cannot reliably cover that. This is consistent with README's explicit slow-download INCOMPLETE warning, not a new objection to the approved time limit. Fetch deadline is launch+1,530 s (`run_realprobe.sh:157`); it stops at Q2 regardless of sampled values (`:187`). Nominal sequential caps exceed STAGE_END and are clipped; later work may be skipped. No measured H200 throughput or complete-time promise follows from the retained timings. Outer boot/sync/fetch-back/stop remain the accepted operator allowance.

**Abort evidence:** stages write progress and atomic stage snapshots (`realprobe.py:86-98`); item exceptions are retained and nonpassing. Normal timeout receipts classify computing versus waiting (`rp_lib.sh:54-59`; `rp_summary.py:132-166`). A fetch fatal/cap error retains FETCH_ABORT/state and returns 4 through the summary; missing receipt is INVALID. Successful summary writes REPORT/SUMMARY. An early preflight error, watchdog/signal exit 143, or KILL need not produce REPORT/SUMMARY; preserve partial logs/JSON/tmp files and WATCHDOG/scratch receipts and treat the batch as nonpassing. Cleanup is attempted on signals, not evidence of successful deletion. No weight bytes intentionally enter results; the operator must still fetch surviving evidence and verify deletion/VM stop.

## Sealing

**MEASURED:** `md5sum -c --quiet RP/PINS_v2.md5`, `(cd RP && md5sum -c --quiet MD5SUMS_v2)`, and the frozen `reviewed_r1/MD5SUMS` all passed before writing this review; round-1 top-level PREREG/PINS/MD5SUMS are byte-identical to their frozen copies. Their top-level old MD5SUMS is intentionally no longer a checksum of the revised runtime files.

```text
PREREG_v2.md  189692f5185ab3d352a041c21e000844
PINS_v2.md5   5ef1595adc4f3d2ee9469cc90ea37ec7
MD5SUMS_v2    1d31e7eefa7efaf3ed402435e570e535
patch.diff   d3dc7926f67935872d8a0234ffd25c6b
```

The launcher's first pin check is PINS_v2, before base/GPU/runtime work (`run_realprobe.sh:39-47`), and it includes PREREG_v2 and executable inputs. The helper library is sourced immediately before that check (`:31`); this is an input checksum check, not a security boundary against malicious shell code. Base-tree hashes are checked next, overlay copies verified (`:83-92`), and the new pins copied into results (`:150`). Fixed layers/widths/seeds and “what arrived by Q2” are sealed; no data-dependent threshold or retry/mirror choice was found. Image tag is recorded/resolved at runtime, not immutable image-digest admission; that already disclosed environment uncertainty remains.

Unverified: native sm_90a builds/execution/numerics/soak, real eight-rank memory/concurrency, actual CDN behavior or throughput, future judge user/mounts/CPU settings, real activations/routes/collectives/full model, and operator price/start/stop actions. No change to the serving patch is needed to repair these probe defects; fixes need a new seal and focused review.

All reviewer-owned jobs completed. Final PINS_v2/MD5SUMS_v2 checks passed after the CPU suites; the frozen patch and sealed inputs remain unchanged.
