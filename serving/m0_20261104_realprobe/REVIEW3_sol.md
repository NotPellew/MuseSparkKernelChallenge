# Sol round-3 delta review

**Verdict: OK-WITH-RISKS. No blocking defect found under this round's realistic-failure standard.** Written 2026-11-04 13:25 UTC, after `date -u`. RP2-S1..S5 and Kimi R2-1..R2-3 are closed in substance for this batch's decision. This is a favorable review of spending the bounded diagnostic session, not a prediction that its measurements will pass or that a first serve check will succeed.

`RP` means `serving/m0_20261104_realprobe/`; `M` means `serving/m0_20261103/out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py`; `B` means `serving/m0_20261103/box/m0_box.py`. **MEASURED** below includes current source/CPU inspection, reproduced CPU controls, and explicitly identified retained receipts. **CLAIMED** identifies an unmeasured native scenario or estimate.

## Findings and residual risks, ranked

### R3-S1 — MEDIUM / residual session-waste risk: native image and NVML compatibility remain unexercised

**MEASURED.** The actual local image ID is `sha256:8cfc5a72cb296771f5f8a4a4688cb6d05685610a830cbb616fa4ab0eb7bb2b0a` (`docker image inspect -f '{{.Id}}' lmsysorg/sglang:dev-muse-spark-open`). The latest retained H200 receipt instead identifies `sha256:11244d805109814bad974f763a0b5255ce41a42c89da36acf2bb2a9f3ec5db61` (`h200/results/m0qual_20261104T001640Z/batch_env.txt:11`). Both use the same image name; the launcher requires that name to exist, never pulls, and records the actual ID/config (`RP/box/run_realprobe.sh:18,68,180-186,198`). It does not require the local ID, so this known difference does **not** itself refuse the H200 launch.

**MEASURED local CPU check:** a disposable `docker run --rm --pull=never --network none`, CUDA hidden, 1 GiB/one CPU, successfully imported `torch` and `pynvml`: Python 3.12.3, torch `2.14.1+cu130`, `nvmlDeviceGetMemoryInfo(handle, version=None)` present with `.total/.free/.used` integer fields. The retained box build also reports torch `2.14.1+cu130` (`h200/results/m0qual_20261104T001640Z/01_build/run/stage_build.json:9`). This reduces, but does not eliminate, image drift risk.

**CLAIMED realistic failure:** the box image lacks a compatible NVML Python/driver combination, or its default eight-process build exceeds the budget. `MemPoll()` is instantiated without a fallback after synthetic generation (`RP/box/realprobe.py:718-723`); an initialization exception becomes a stage crash. Persistent polling failure yields zero samples and INCOMPLETE (`:601-612`; `rp_summary.py:258-261`). Correct kernels would then not reach COMPLETE. No such incompatibility was demonstrated; this is an explicit native unknown, not a reason to add stages or block this diagnostic run. Local CPU fixtures cannot establish VM NVML reads, compiler concurrency, real-data numerical outcomes, or CUDA-only router/GEMM behavior.

### R3-S2 — LOW / evidence-handling note: watchdog termination can omit the final summary

**MEASURED.** The watchdog's hard action kills the launcher before doing removal and writing its cleanup receipt (`RP/box/rp_lib.sh:159-181`); it never invokes `rp_summary.py`. Signal exits also call cleanup and exit without entering the final summary section (`run_realprobe.sh:173-174,238-253`). Thus the general wording that the summary is still written must not be read as a guarantee for every watchdog/signal path. A cleanup that consumes the remaining hard-end allowance can also leave the bounded summary unstarted.

**Realistic consequence:** a hung stage can leave incremental stage JSON/logs, a watchdog log and cleanup receipt, but no `REPORT.md`/`SUMMARY.json`. This does not erase the host-mounted raw results. The summary is stdlib-only and can be regenerated after fetch-back (`RP/README.md:36`). Under the stated outer session, stopping the VM remains unconditional on launcher success; exit 6 or -9 is not an instruction to leave it running. Neither the launcher nor its watchdog stops the VM itself. I did not inspect/run the operator's outer script, so that unconditional stop/fetch behavior is an assumption supplied by the task, not independently qualified here.

### R3-S3 — LOW / precision of claims: the validator and control are substantially stronger, but not literally exhaustive

**MEASURED.** `rp_summary.py` is 938 lines, with explicit independent constants, six question checkers, one verdict selection and no second COMPLETE decision (`:33-61,894-913`). It is small enough for a direct audit, although substantial. `need()` requires listed fields and types; it does **not** reject extra fields (`:86-102`). Some report-only derived values are not rederived: e.g. `gap_over_aa` is required to be a dict but its values are not checked, and module timing dictionaries are not checked internally (`:231-232,401-403,473-474`). A standalone summary can say COMPLETE with an unverified cleanup receipt, which it names as report-only (`:794-802`); **launcher exit 0** additionally requires verified cleanup (`run_realprobe.sh:249-253`).

The control genuinely runs producer stage functions and the frozen admission code, but not every field is produced by an unmodified native stage. Its Q5 parent is a test replacement (`tests/control_from_producer.py:358-396`): process/environment/barrier/memory facts, return codes and wall times are synthesized; the real `q5_parent_finalize` derives the aggregate lists/verdict. Its soak record is synthesized (`:310-321`), with an AST check of field names, not a native invocation or proof of values/types. Fetch completion and cleanup observations are synthesized too (`:443-460`). These substitutions are disclosed. I compared the critical synthesized Q5 fields with `realprobe.py:688-762`, and the soak fields/pass formula with `B:1477-1542`; I found no hidden producer/validator mismatch. Do not describe this control as native-stage coverage or as making every field-name/type drift impossible.

The remaining ways to construct internally impossible trees are notes, not blockers under the specified standard. I found no plausible producer bug through these residual holes that would reverse this batch's first-check decision. Existing controls already exercise the decision-bearing omissions, wrong-arm identity and raw numerical failures.

## 1. Round-2 closure

| finding | disposition and current evidence |
|---|---|
| RP2-S1 / Kimi R2-1: missing/raw/contradictory evidence and wrong arms | **Closed in substance.** Q1 keys/history/log strings/gates/forwards are derived and compared (`rp_summary.py:315-463`); Q3 oracle/isolation/route fields and eight-rank provenance required (`:470-564`); Q2 refusal must be present (`:605-619`); Q5 barrier, samples and aggregates checked (`:231-268`); Q4 identity, prepares, synced maxima and verdicts checked (`:681-761`). Exact define tuples replace selected-flag checking (`:58-61`). See reproduced results below and the qualification of exhaustive-schema language in R3-S3. |
| RP2-S2: false successful cleanup | **Closed.** Removal by known name is unconditional on listing, and success is independently verified (`run_realprobe.sh:135-143`; `rp_lib.sh:99-119`). Real-daemon receipts below cover normal, hung-stage and watchdog removal, and an honest exit 6 when scratch remains. |
| RP2-S3: layer-1-only cache / wrong order | **Closed.** Per-rank observed keys accumulate in order 1,2,31,59 (`realprobe.py:902-978`), checked independently by the summary (`rp_summary.py:446-462`). The producer-generated second-key variant reproduces the previously missing case. |
| RP2-S4: stock-only NaN spuriously INVALID | **Closed.** Stock-relative metrics may be nonfinite with a recorded nonfinite stock arm; finite M0d/oracle metrics remain required and M0d nonfinite remains B2 (`rp_summary.py:499-514`). This policy is for Q3; Q4's qualification rule still requires finite stock A/A (`:671-673`), as preregistered. |
| RP2-S5: stale PID / signal before completion | **Closed in substance.** Completion is checked before signalling, signals match pid plus kernel start time, completed normal/error cleanup cancels the watchdog, and fetcher signalling uses its identity file (`rp_lib.sh:76-95,146-166`; `run_realprobe.sh:112-120,173-174`). Retained S4 demonstrates no signal to the completed/wrong-start-time victim. |
| Kimi R2-2: pre-norm rounding / routing fidelity | **Closed for the requested correction and disclosure.** Norm takes FP32 stream and rounds the output once (`realprobe.py:1007-1016`). Native-vs-JIT sigmoid, accumulation and division differences are explicitly disclosed (`PREREG_v3.md:97-107`). Q3 remains conditional/report-only; no exact-token inference follows. |
| Kimi R2-3: late watchdog arming | **Closed.** Arming now precedes pins, hardware and host preflight (`run_realprobe.sh:34-50`). The remaining argument-parsing/sourcing gap precedes result/scratch/container creation and is disclosed (`PREREG_v3.md:17`). |

## 2. Could a correct real run reach COMPLETE?

**MEASURED source/CPU answer: yes; no inevitable native schema/type/define mismatch found. Native success remains UNKNOWN.**

- Real tensors are copied into actual SGLang parameters with explicit dtype/shape checks (`realprobe.py:268-284`). `Scratch.load` returns CPU tensors unless a device is requested (`:212-222`); the Q1 copy path handles that deliberately. Q3 moves expert weights/front-end tensors to `DEV`; its shape-only Q2 guards live on `DEV` (`:1191-1198,1259-1263,1287-1305`). CPU key device `None` versus CUDA index 0 does not change tuple-suffix validation or per-rank key equality; seed and own key use the same device index (`:873,967`; `rp_summary.py:365-371,454`).
- Native measurement helpers return Python ints/floats/bools, not tensor-string metrics (`realprobe.py:245-248,296-330,334-408,446-447`; `M:4027-4041`). Logged and recomputed gate strings use the same `.1e` formatting and gate order. CPU controls exercised nonzero error values and replay/log identity, rather than only all-zero formatting.
- Independently compared `M._kernel_defines` against `rp_summary.pair` for **SC6, PRMT and LUT, default and swapped: 6/6 exact matches MEASURED**. Wider real scale-byte ranges therefore do not accidentally select an unrecognized tuple. PRMT is allowed/report-only; LUT remains the deliberately predeclared B4, not a schema accident.
- Timing values of zero are accepted for stock first/second calls (`rp_summary.py:272-278`). Replacing all those times and `prepare_s` by zero in a temporary copy of the producer control returned **0 MEASURED**. No positive-only requirement is applied to rounded hook/module times. NVML uses integer byte counts converted by the same `mem_record` in control and producer (`realprobe.py:563-612`); zero samples is intentionally nonpassing, not a type mismatch.
- Inventories align: Q1 **32** items/**19** recomputed gates; Q3 **46** cases/rank/**44** sums per complete layer; Q2 **480** guards; Q4 **322** cases/**28** soaks (`realprobe.py:55-69,931-978,1129-1169,1290-1310,1388-1466`; `rp_summary.py:33-54,443,545,554,605,685,730`). Partial data, stage caps and incomplete prepares cannot become a normal complete report.

**Reproduced this turn:** imported `tests/control_from_producer.py` with `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= .venv/bin/python -B -I`, called `generate(v, tmpdir/v)` for every `VARIANTS` entry, and removed the entire temporary tree in `finally`:

```text
clean              0
prmt_l2_l31        0
conditional_l31    0
certain_l2         1  (eight B3s, no INVALID)
forced_l59         0
```

Independent temporary-copy mutations using `rp_summary.main` returned: wrong Q1/Q2/Q3 stage verdict **1 each**; missing Q3 oracle measurement **1**; absent Q2 refusal **1**; Q4 `variant=m0c` **1**; failing synced-oracle maximum **1**; contradictory Q5 build aggregate **1**; zero Q5 polling samples **3**. Each named its intended reason. These are CPU validator tests, not H200 measurements. Existing regression receipts claim **60/60** (`tests/out/reviewers_regress.log`); I read that log but did not rerun its whole Docker/adversarial suite.

**MEASURED current integration reproduction:** `PYTHONDONTWRITEBYTECODE=1 bash serving/m0_20261104_realprobe/tests/judge_image_cpu.sh` returned **0, JUDGE_IMAGE_CPU 28/28 OK**, finishing 2026-11-04 13:27 UTC. This exercised the actual SGLang class/hook, parameter dtypes/shapes, Q2 guards and Q3 front-end plumbing on CPU. Its native kernels are stand-ins and its reduced/opened Q1 gates are explicitly rejected by the validator (J27/J28); the separate producer controls above use the frozen module's unmodified sweep and bounds. This result does not qualify CUDA numerics. The script's disposable containers/tree/work directory were removed; the reviewed seals still verify afterward.

## 3. Q1/B3 and slow downloads

**MEASURED.** Every successful sampled key is retained per rank (`realprobe.py:907-916`), and processing order is explicitly increasing (`:936`). The summary derives the same history instead of trusting its label (`rp_summary.py:446-462`). For a fallback, OOM/build/guard/latch remains certain B3; short-sweep failure remains B3; a full-sweep failure at layer 1 or with complete history remains B3; a new key at 31/59 that fails only full-only gates with unknown intervening history is named CONDITIONAL (`:376-399`). A failed recomputation is not silently promoted to a successful serving admission.

This preserves the *observed* fallback, its raw gates and reason; it correctly declines to assert that serving must run that full sweep at an unsampled-history layer. Some conditional cases could indeed fall back in serving if no intervening layer cached the key. That uncertainty is explicitly retained, not resolved in M0d's favor. Q3 short-sweep prepare fallbacks remain B3 (`rp_summary.py:535-536`), so the reduced classification does not hide a failure of gates every serving mode needs.

**MEASURED plan arithmetic:** 2,241 items, **40,572,465,152 bytes** total; Q1 **28,991,029,248 bytes**. Filtering `fetch_plan.json` on `group == "q1"` gives layer order/count `(1,32),(2,32),(31,32),(59,32)`; the stage independently enforces its order. At **35 MB/s CLAIMED sustained transfer**, Q1 bytes alone take about **828 s**; this is a necessary throughput estimate with download overlap, not a measured completion guarantee.

Layer 59 last is an acceptable information tradeoff **because its absence is INCOMPLETE, never permission for the first check** (`rp_summary.py:347-349,443-445`; `PREREG_v3.md:88-93`). Its wider retained range is real and relevant: L59 down starts at `0x44` versus L2 `0x4f` (`serving/REAL_WEIGHTS_2026-10-27.md:116-121`); both remain inside SC6's `0x40..0x7f` guard, and the greater late-layer gate/up scale disparity also matters (`:39-49`). Neither makes a missing late layer safe to waive. Changing the order is unnecessary for the approved conditional-history policy. The literal prefix description assumes ordinary slow transfer; parallel fetch workers/retries can finish individual later items first (`hfrange.py:540-554`), while Q1 still processes in serving order. That wording nuance is not a blocker.

## 4. Cleanup/watchdog evidence and sudo Docker

**MEASURED retained evidence, not re-run by this review:** `tests/docker_cleanup_real.py:52-54,94-123` extracts the launcher's actual arming/cleanup/final-exit segments and shortens the deadlines. The container really runs on the daemon, with no GPU/network and `--pull=never`; only the workload/fetcher are stand-ins. It does not execute H200 preflight or use sudo (`:101,116-119`).

- Normal removal verified container/scratch absence and stopped fetcher/watchdog (`tests/out/docker_real/S1_normal.json:4-26`). Its exit **1** is expected for this deliberately stage-less tree, not a test of successful numerical completion.
- A hung stage plus an exec-surviving in-container sleep was removed by name (`S2_hung_stage.json:4-26`; `docker_cleanup_real.py:178-191`).
- Hard watchdog action verified removal before its shortened hard end (`S3_watchdog_fires.json:4-27`).
- Completion and wrong-start-time signalling controls left the victim alive (`S4_identity.json:6-19`).
- Unremovable root-owned scratch produced **exit 6**, no completion marker and an armed watchdog; the retry honestly remained unverified (`S5_unverified.json:4-26`; `S5_unverified_after_hard_end.json:4-27`). Test-owned scratch was subsequently removed (`tests/out/docker_cleanup_real.log`, S5 cleanup/Z results).

The VM command form is the established one: ordinary `docker info`, then `DOCKER=(sudo -n docker)` if required, and all operations use `"${DOCKER[@]}"` (`run_realprobe.sh:64-68,198-207,135-143`). This matches `serving/m0_20261103/box/run_m0_qual.sh:88-91,170-176`. The watchdog serializes/reconstructs those two fixed words and also uses the array (`rp_lib.sh:167-181`). I found no sudo argument-splitting or different-daemon bug. Actual sudo policy/VM daemon liveness were not tested locally. On a daemon timeout it can still leave removal **unverified**, but no longer call it successful; the outer VM stop bounds the session. See R3-S2 for summary availability on the kill path.

## 5. Sync, preflight, paths and permissions

**MEASURED:** all **5,552** paths in `PINS_v3.md5` plus `manifest/sglang_base_tree.md5` are covered by `SYNC_FILES.txt`'s files/directories. The imported local dependencies of the relevant `B`/`replica_core`/reference paths are included. `md5sum -c --quiet` passed for both pin sets, and `(cd RP && md5sum -c --quiet MD5SUMS_v3)` passed. Top seals match:

```text
PREREG_v3.md  8d7e20020bfc39ab6728399d2d07c846
PINS_v3.md5   a5169cd759327f8df88ae97c78febd6d
MD5SUMS_v3    f598a57a01a85d1e655b6ea40a0e7f66
patch.diff   d3dc7926f67935872d8a0234ffd25c6b
```

Launcher paths derive from its own repository location (`run_realprobe.sh:16-17,32`). It checks pinned source, H200, tools, Docker/image availability and disk space before container work (`:49-75`); proves host result/lock writability, with the documented narrow `--fix-perms` route (`:76-87`); uses fresh results/tree/scratch directories (`:90-94`); makes the tree traversable (`:177`); and proves container result writability (`:207-208`). Root-produced results are chowned before container removal with host sudo fallback (`:135-140`). Scratch is host-fetched and mounted read-only, so the real weight writer normally leaves it host-owned (`:193-201`). The read-only repository, writable result bind, tree and scratch mounts are consistent with the stage paths. The launcher records GPU count but only requires that the first GPU be H200 (`:56-59`); the stipulated single-H200 instance remains the operator's selection, as in the prior qualification, rather than an exact-one-GPU rejection in this script.

The launcher neither starts a VM nor makes retry/price decisions. Price strictly below $3, exactly one start attempt, the outer 30-45 GPU-minute allowance, fetch-back and confirmed stop remain the already accepted operator obligations. No newly found path spends another start attempt or quota.

## Verification limits and cleanup of this review

No VM/box/GPU execution, okc, Git command/write, install, child agent, external network, token read/use or secret output. Only this review file was edited in the repository. Temporary control/mutation trees were removed. CPU-image work used `--pull=never --network none`, CUDA hidden, bounded CPU/memory; MemAvailable immediately before the integration fixture was **17,229,940 kB MEASURED**. Native real weights, sm_90a/Marlin, eight-rank default build/memory, VM NVML, transfer rate, sudo cleanup and the outer stop have not been qualified by this review. Accepted range-integrity, whole-model/unsampled-history and proxy limits were not reopened.

**Review-execution mistake, separate from the batch verdict:** after my integration returned 28/28 at 13:27 UTC, I saw a remaining `/var/tmp/rp_jwork_nHYp99` and incorrectly assumed it was my fixture's residue. I removed its synthetic `scratch`/`fetch` through a CPU-only, no-network, no-pull cleanup container, then removed the directory. A subsequent check showed another active fixture container `ab1d7bc35a3a` mounted that path; the directory's birth time was 13:27:01 UTC, rather than my fixture's 13:19 start. That concurrent fixture's result may be invalidated by my cleanup and should not be counted as independent evidence. I informed the user immediately after establishing the active mount and left that container untouched. My own 28/28 result predates this deletion; no real weights, repository source or sealed input was removed. This mistake does not demonstrate a launcher defect, but it is a limitation on concurrent local-test evidence from this review window.
