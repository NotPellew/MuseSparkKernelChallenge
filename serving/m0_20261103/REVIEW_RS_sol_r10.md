# R-S (Sol), Round 10 delta review

**Single-H200 qualification batch: BLOCKED.**

Written after `date -u`: **2026-11-03 13:36:03 UTC**. The three original r9 blockers are closed. One P2 completion gap remains in the fix's new requirement that all five M0c arms be mandatory in timing: the stage and summary still accept explicitly invalid non-default-arm durations, including the A/A arm, with their statistics absent.

Scope: only B-R9-1/2/3 and the changed mode, range, pooled-evidence and mandatory-arm enforcement. The modules and generator were authenticated, then excluded from renewed implementation review. No Git, OKC, box/VM action, install, compilation, GPU execution or child agents. Repository writes are limited to this report; executable probes and synthetic result trees are under `/tmp`. The CPU fixture suite's image-preflight checks started no containers.

**Evidence labels:** MEASURED(source/CPU) means this review's source inspection or CPU execution. MEASURED(retained) identifies an existing receipt, not a fresh hardware run. Fixture durations/errors below are injected values, never measured GPU performance. All bounds and inventory sizes quoted from code are MEASURED source constants. H200 runtime and serving qualification remain UNKNOWN.

Paths below are relative to `serving/m0_20261103/` unless absolute.

## Blocker

### B-R10-1 — P2: “all five mandatory” stops at arm presence; invalid configuration/A-A timing still qualifies

**Locations:** `box/m0_box.py:1662-1664`, `:2012-2035`, **`:2183-2197`**, `:2233-2235`, `:2304-2315`, `:2321-2326`, `:2823-2829`. The new policy is stated in `box/README.md:50-53`.

`mandatory_check()` now requires stock plus every M0c configuration before timing, and the gate/pool validators check each configuration's numerical evidence. However, `timing_evidence_problems()` still iterates the old `MANDATORY = (stock, m0c)` for durations and medians, and requires only `m0c/stock`. `timing_stats()` correctly records an invalid non-default arm in `bad_durations` and withholds its medians and paired ratios, but neither the stage verdict nor the summary treats that recorded failure as fatal. Thus “mandatory” configurations can have no usable timing; in particular the A/A noise comparison can disappear from a successful qualification.

**MEASURED(CPU), concrete proof:** `/tmp/rs_r10_delta_cpu.py`, receipt `/tmp/rs_r10_delta_cpu.log:15-24`.

- Run the real `stage_timing()` through `main()`, on inert CUDA, with all planned arms, passing captures/pools, valid clock reads and positive durations for the other arms. Return zero for every duration of `m0c_on`: **exit 0 / REPORT**, `timing_evidence.problems=[]`, despite its recorded `30 of 30 durations not finite positive` at each serving T and absent medians/ratios.
- Repeat separately for `m0c_swapped`, `m0c_off` and `m0c_aa`: the same **exit 0 / REPORT**.
- Put the equivalent explicit `bad_durations` and missing medians/paired ratios into otherwise complete box result trees. The actual summary returns **exit 0 / QUALIFICATION PASS** for each non-default arm. The nsys evidence remains complete; profiling does not substitute for clean timing or A/A.
- Positive discriminator: apply the same fault to default `m0c`; the stage returns **exit 3 / INVALID** and the summary **exit 1 / FAIL**.

This is a gap in Round 10's expanded mandatory-arm policy, not a reopened kernel review or a claim that a physical timer returned zero.

**Concrete fix:** use `MANDATORY_ARMS` for the duration/median checks in every required timing scope, and require finite positive median/p10/p90 for the candidate comparison pairs already in `PAIRS` (`m0c/stock`, each configuration/default, and A/A/default). Keep the shared validator in the real stage and summary. Add real-stage and summary must-FAIL probes for each non-default arm's invalid duration, absent median and absent paired comparison, alongside the clean all-arm positive control; re-pin the changed driver/fixtures. No kernel change is needed.

## Original blockers: CLOSED

### B-R9-1 — CLOSED: local mode cannot enable the stub/relaxation on the H200

**MEASURED(source):**

- `box/run_m0_qual.sh:57-83` authenticates pins, validates `M0_BOX_LOCAL` as 0/1, reads all GPU names and compute capabilities, and refuses local mode on H100/H200/GH200-by-name or CC 9.0 before Docker or results allocation. `GH200` is covered by the `H200` substring. Box mode requires an H200. An unsupported `compute_cap` query does not reject a named H200.
- `box/m0_box.py:237-257` reads the visible devices through **PyTorch's CUDA interface inside each container**: `is_available()`, `device_count()`, `get_device_name(i)` and `get_device_capability(i)`. It does not trust the host's recorded name as the live identity. The launcher supplies `--gpus all` and explicitly passes the chosen mode (`box/run_m0_qual.sh:169-173`).
- Every GPU-stage `main()` calls `mode_gate()` before creating its run directory (`box/m0_box.py:3148-3150`). Local mode requires at least one visible GPU and no box GPU. `env_check()` independently rejects local/H200, without requiring failure injection (`:286-301`). In normal box mode it records the current CUDA device and requires capability 9.0.
- `stub_source()`, `stub_install()` and local `tol()` independently call `require_local()` (`:276-283`, `:340-343`, `:381`, `:398-405`). Recorded host/stage contradictions and missing passing-stage hardware records fail summary/nsyscheck (`:2983-3014`, `:3020-3024`, `:3061-3062`).

**MEASURED(CPU), my r9 reproductions rerun:** `/tmp/rs_r10_delta_cpu.log:4,9-14`. With inert H200 identity and no failure injection, frozen r9's actual `env_check()` accepts local mode; r10 refuses. Candidate error 0.1 on the inert H200 timing path REPORTs with local mode under r9; r10 refuses **exit 2 before the run directory exists**. With local off, both return INVALID. The synthetic H200/local tree with invalid clocks, missing clean statistics and candidate error 0.1 PASSes r9 summary/nsyscheck; r10 returns **summary FAIL / nsyscheck not OK** for the mode contradiction.

**Legitimate box positive controls, MEASURED(CPU):** `/tmp/rs_r10_positive_cpu.log:1-7`. The actual launcher with fake SMI accepts named H200 with an unavailable capability query, H200 NVL and H200 141GB HBM3 in box mode. The actual `env_check()` accepts inert CUDA identity `NVIDIA H200`, `[9,0]`, `local=False`, with the real pinned module bytes and overlay metadata. The actual `gpu_identity()` enumerates a consumer GPU plus H200 and refuses local mode. This establishes source/CPU compatibility with the intended identity; it is not an actual container/H200 launch.

### B-R9-2 — CLOSED: nsys checks all planned T and all candidate configurations

**MEASURED(source):** fixed `NSYS_PLAN` (`box/m0_box.py:175-178`) binds box profiling to serving T 8/32/128/256 and 30 replays, independently of surviving records. `nsys_problems()` requires each T/range/gate exactly once and exactly the planned arms, permits only M0/M0b UNAVAILABLE, checks every profiled arm's gate/pool, and rejects extra T/ranges (`:2391-2421`). Each expected range needs the planned NVTX-instance count, enough instances of the expected WGS/Marlin kernel, and no opposite-arm kernel (`:2429-2456`). Both launcher and summary consume this check (`box/run_m0_qual.sh:284-297`; `box/m0_box.py:2810-2818`, `:3017-3036`).

**MEASURED(CPU), my r9 reproductions rerun:** `/tmp/rs_r10_delta_cpu.log:5-6`. Marlin substituted into the `m0c_on` ranges, and a whole T256 removed from JSON ranges/gates and the kernel CSV, each PASS frozen r9's actual summary/nsyscheck. Each now gives **summary exit 1 / FAIL and nsyscheck exit 1 / not OK**, for the relevant wrong-kernel or missing-T reasons. The supplied suite also passes its negative cases for other configurations, duplicate/unplanned ranges, short replay counts and controls still profiled after UNAVAILABLE.

**No healthy-plan/count incompatibility found, MEASURED(CPU):** `/tmp/rs_r10_positive_cpu.log:8`. The actual nsys stage on inert CUDA, with release box defaults and all arms, emits the expected **32 distinct range tags, 30 replay calls each (960 total)**. A kernel CSV built from those observed tags/counts, including two different WGS kernel rows per FastMoe range, passes nsyscheck and summary. The checker sums WGS instances and does not incorrectly require only one kernel row or exactly one WGS invocation per replay. The launcher's box arguments preserve these defaults (`box/run_m0_qual.sh:203-204`, `:284-285`; `box/m0_box.py:3137-3142`).

**MEASURED(retained/read-only validation):** the existing r10 local run's real nsys CSV (`h200/results/m0qual_20261103T131510Z_E4e0k0/04b_nsys/`) revalidates with **8 planned ranges, no problems** (`/tmp/rs_r10_positive_cpu.log:9`). No retained result was rewritten. Exact native H200 attribution remains a runtime observation for the batch.

### B-R9-3 — CLOSED: recorded small-T failures are independently rejected

**MEASURED(source):** `gate_pooled()` persists each arm's per-row error/reference norms and stock's norms against candidate and oracle (`box/m0_box.py:1811-1851`). `rederive_rows()` and `arm_small_t_problems()` enforce the complete 28-row T1..7 inventory, finite nonnegative norms, recorded/recomputed agreement, every candidate row <= 5.2e-3 and pool <= 1.0e-3 (`:2070-2116`). `small_t_evidence_problems()` requires every M0c configuration, checks stock rows/pools, and allows a failing control record only when UNAVAILABLE and absent from measurement (`:2119-2158`). Timing, nsyscheck and summary call these shared checks (`:2304-2305`, `:2420-2421`, `:2823-2826`).

**MEASURED(CPU), my r9 reproductions rerun:** `/tmp/rs_r10_delta_cpu.log:7-8`. A recorded default-arm `row_max=0.02` over a passing pool, and non-default `m0c_on` pool/rows 0.02, PASS r9 summary/nsyscheck but now give **summary exit 1 / FAIL and nsyscheck exit 1 / not OK**. The former rejects the inconsistent row record; the latter rejects the reconstructed row and pool violations. The supplied suite independently covers genuine low-norm row violations, missing/inconsistent/nonfinite norms, all candidate records, stock failures and UNAVAILABLE-control reconciliation. Native-shape CPU BF16 and all-zero records reproduce the stage's row maximum and pooled arithmetic (`/tmp/rs_r10_delta_cpu.log:25-26`).

## Verification and artifact identity

**MEASURED(CPU), fresh:** the unmodified suite completed **305/305 OK, exit 0** (`/tmp/rs_r10_fixtures.log:340`). Both changed shell files pass `bash -n`. Independent probes `/tmp/rs_r10_delta_cpu.py` and `/tmp/rs_r10_positive_cpu.py` completed with assertions intact. Python execution used isolation and bytecode suppression:

```sh
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 \
  .venv/bin/python -I -B serving/m0_20261103/tests/box_fixtures_cpu.py
```

Frozen r9 was loaded without editing it. For its live `env_check()` counterfactual only, relocated input paths were bound to the byte-identical, authenticated current module copies; inert CUDA/SGLang metadata supplied the same r9 hardware reproduction. Validator logic was unchanged. The new schema was retained in positive/negative synthetic trees so r10 rejected the intended defect rather than merely an obsolete schema.

**MEASURED(CPU), fresh:** all manifest entries authenticate: current **323/323**, pins **17/17**, frozen r9 **286/286**. No manifest was changed. Identities remained the following through the final recheck:

```text
MD5SUMS_ALL             6967c507875cf44715b9e109d2543b0f
reviewed_r9/MD5SUMS_R9  7d16e9162f5dac3973caa7080a6e9054
box/PINS.md5            1b246e89f7ca4782439ef93c8f241228
box/m0_box.py           06de9f15ee83f5dc2f77247ce2f1b4bd
box/run_m0_qual.sh      63670d1370bc359fcff63d0093387adc
box/local_preflight.sh  6ad8da0e6f6ec8bba6f8351627afce43
tests/box_fixtures_cpu.py 46d4bc8277f07a0c741500ca3d6022b7
M0c module             52478b9e2cb8161ff7a35a3ddf0698f2
M0b module             bd7e7e948ad5f02ce33ad3707b19d6b6
M0 module              76df71b3c0562e147f51eee0a17da80d
make_port_m0.py         7f6ef41dec3981875c97583c4436565a
port_tail_m0.py         28f4d634b1e2a0b2a5819f7d2990c54c
```

The three module files, generator and port tail also compare byte-for-byte with frozen r9. The authenticated r10 build-matrix and local-preflight receipts were not rerun; no compiler or hardware result is inferred from their existence.

## Residual risks

1. Actual H200 identity exposure, native nsys schema/attribution, numerical margins, race behavior and valid timings remain UNKNOWN here. CPU/inert positives establish host logic only.
2. Per-row norms are recorded evidence, not tensors independently recomputed by summary; deliberate coherent forgery is outside this review's evidence-validation claim.
3. The accepted small-T pooled policy retains its localized-error admission window; this delta does not change or requalify that policy.
4. Real weights, full depth, TP8/EP8 collectives, served text, throughput and TTFT remain UNKNOWN. Operator GO/price/start/teardown constraints are outside this script delta.

The original r9 mode, nsys-inventory and small-T-record findings are closed. The exact r10 batch remains **BLOCKED on B-R10-1** until its expanded mandatory timing policy is enforced in both stage and summary.
