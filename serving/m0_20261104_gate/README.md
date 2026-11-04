# Gate measurement (`serving/m0_20261104_gate/`): step 1 of option 1, report only, ROUND 3

- **Round 1:** built 2026-11-04 17:05 to 17:35 UTC; both reviews BLOCKED (`REVIEW_sol.md`, `REVIEW_kimi.md`). Frozen in
  `reviewed_r1/` (its `MD5SUMS` verifies there; the top-level `PREREG.md`, `PINS.md5` and `MD5SUMS` are round 1's seals,
  kept unedited).
- **Round 2:** built 17:52 to 18:10 UTC (`date -u`), on the dev PC only: no VM, no `okc`, no git write, no install, no
  child agent, no sm_90a execution.
- **Untouched:** the frozen module (36e9d2b9), the patch (d3dc7926), `serving/release_m0d_20261104/`, every earlier seal
  and result.
- **Round 2:** reviews `REVIEW2_sol.md`, `REVIEW2_kimi.md` (BLOCKED on decision logic). Frozen in `reviewed_r2/` (its
  `MD5SUMS_v2` verifies there).
- **Round 3:** 18:34 to 18:42 UTC; pre-data decision-logic changes and one data hole only (`PREREG_v3.md` section 0).
- **Rules:** `PREREG_v3.md` on top of `PREREG_v2.md` and `PREREG.md`; sealed in `PINS_v3.md5`, which the launcher checks
  first.
- **Labels:** MEASURED / CLAIMED.

## 1. Box command (after the operator's price gate, one start attempt, the sync of `SYNC_FILES.txt`; stop the VM after)

On the H200, in the synced repo, detached from SSH:

```bash
OP="$(mktemp -d "$HOME/gate_ops_XXXXXX")"
setsid nohup bash serving/m0_20261104_gate/box/detached.sh "$OP" --fix-perms > "$OP/detached.log" 2>&1 < /dev/null &
```

**Poll** with short, independent SSH calls:

```bash
cat "$OP/results_path" "$OP/launcher.exitcode" 2>/dev/null; tail -3 "$OP/detached.log"
```

`launcher.exitcode` appears only when the launcher has ended. Evidence is written per item into the results dir while the
run goes. If the site needs the service lock, wrap the `bash .../detached.sh` call in `flock -n <run.lock>`, as the
recovery session did.

- `--mode-check` (run directly: `bash serving/m0_20261104_gate/box/run_gate.sh --mode-check`) checks the pins, the base
  tree and the GPU, then stops.
- **Exit codes:**

  | code | meaning |
  |---|---|
  | 0 | SUPPORTS (narrow, PREREG_v3 4): every failing gate a one-step disagreement with the oracle, the named arithmetic-class defects separated at their achieved dose on these 21 items; candidate bounds only. `SUMMARY.md` opens with `bias statistic viable: yes / no` and the clean arms' signed bias |
  | 1 | DOES NOT SUPPORT (not reproduced, the no-local invariant broken, C1 / C2 failed, a gated dose failed, or a required defect not separated): T3 stops, goes to Yannic |
  | 3 | INCOMPLETE, no verdict |
  | 4 | the fetch failed closed |
  | 2 | preflight refused |
  | 143 | signal |
  | 6 | cleanup NOT verified: check the VM for the container `gate_<pid>_<epoch>` and `/var/tmp/gate_weights_*` first |

- **Results** (`h200/results/gate_<UTC>_<id>/`):
  - `SUMMARY.md`, `summary.json`;
  - `03_measure/run/items/L<l>.r<r>.json` (cases, gate values and counterfactuals, element dumps, failing-row vectors,
    defects), `L<l>.r<r>_rows.csv.gz` (every row, both arms), `L<l>.r<r>_blocks.csv` (every iso block, both arms);
  - `fetch/`, `cleanup_receipt.json`, the stage logs.

  CLAIMED size about 10 MB. No weight or scale value is written there, and no digest of one: positions and change counts
  only (PREREG_v3 2; fixtures P4c / P4e scan for it).
- **Re-run the summary offline** (stdlib): `python3 -I serving/m0_20261104_gate/box/gate_summary.py --results <dir>`.

## 2. What runs (PREREG sections 2 to 4)

| stage | in the judge container | MEASURED basis for its time (realprobe2, same H200 image) |
|---|---|---|
| fetch (host, beside the warm-up) | 104 slices, 19.03 GB, cap 25e9, pinned `hfrange.py` | 91.5 MB/s -> about 3.5 min |
| 01_m0dwarm | builds M0d's two SC6 libraries (Arm A default) | one rank's build 153.8 s while 8 raced; alone CLAIMED 1 to 2.5 min |
| 02_stockwarm (beside 01) | `realprobe.py stockwarm` (pinned): stock Marlin's cold JIT | 229.6 s (T1 first call 220.5 s) |
| 03_measure | 21 items as their slices arrive: M0d (rebuilt FastMoe, no self-test), stock twice, FP64 oracle on the self-test inputs (+ iso1024); stats, dumps, 9 planted defects (3 FastMoe rebuilds per item) | Q1 recomputation about 2.5 s per item, Q3 about 1.2 s per item for 46 cases: CLAIMED 6 to 12 s per item, 2 to 4 min |
| summary (host, stdlib) | PREREG sections 5 to 7 | seconds |

**GPU-minutes (CLAIMED), about 11 expected:**

| step | minutes | basis |
|---|---|---|
| VM start to SSH | 1.1 | MEASURED last session |
| sync and operator preflight | about 1.3 | |
| launcher | about 7.5 | preflight 0.2 + warm-up 3.8 beside the download + measure 3 + cleanup and summary 0.5 |
| fetch-back and stop | about 0.7 | MEASURED 0.65 last session |

**Worst case 20 GPU-min:** 1.1 + 1.5 + the enforced 16-minute launcher hard end + 1.4.

Both are inside T3's 45-minute total for option 1 and this step's 20.

## 3. Files

| file | role | md5 |
|---|---|---|
| `PREREG_v3.md` | the round-3 gates, bias field, claims, owner row | in `PINS_v3.md5` |
| `PREREG_v2.md` | the round-2 rules, where v3 does not supersede them | in `PINS_v3.md5` |
| `PREREG.md` | the round-1 rules (sections 1-3, 8-9 still hold) | in `PINS_v3.md5` |
| `box/gate_lib.py` | statistics and planted defects (pure torch) | |
| `box/gate_probe.py` | the GPU stages | |
| `box/gate_summary.py` | the rules; stdlib | |
| `box/run_gate.sh` | the launcher | |
| `box/detached.sh` | the SSH-independent start | |
| `manifest/items.json`, `expected_gates.json` | made by `local/make_plan.py` from the batch record (md5 1ca7aee0) | |
| `manifest/fetch_plan.json` | the realprobe plan's own items | |
| `tests/fixtures_cpu.py` | CPU fixtures; log in `tests/out/` | |

**Reused by pinned md5, unchanged:**

| file | md5 | checked |
|---|---|---|
| `serving/m0_20261104_realprobe/box/realprobe.py` | 29f0846e | checked before import |
| `rp_lib.sh` | 229f9acb | checked before it is sourced |
| `hfrange.py` | d6706adb | |
| its `manifest/` | | |
| `m0_box.py` | 65a867d7 | |

## 4. Local tests

`OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun .venv/bin/python -I serving/m0_20261104_gate/tests/fixtures_cpu.py`
(log: `tests/out/fixtures_cpu_r3.log`; earlier rounds' logs are kept as `tests/out/fixtures_cpu.log` and `fixtures_cpu_r2.log`).
Round 3 adds: the new gate dispositions (C3 and the K-expert bands report-only, a zero-dose K-expert must fail, the
retained 0.0016990147 dose supports), the `bias statistic viable` field (yes on the clean run, no for a biased clean arm
or a defect caught without bias), and the tiny-digest leak shape.

| part | covers |
|---|---|
| L | the statistics on exact BF16-grid answers; the per-instance cause classes F1 / F2 / REFUTES on rows with known answers, incl. Sol's every-element-one-step counterexample (F2); dose and two-sided bias |
| R | **round 2's real-expectation regression:** the producer's reproduction path driven by the retained real batch values (`stage_q1.json`) gives 0 mismatches on all 21 items (round 1's producer: 147, MEASURED); its gating reproduces the batch's own pass / fail flags; constants agree |
| C | the transfer cap |
| S | pins and static checks, incl. the launcher checking `PINS_v3.md5` first |
| P | the measure stage end to end on stand-ins: every defect wired with its dose; the no-local-routes invariant; the cause records; **no weight / scale data in any result (leak scan, with a positive control)**; the summary's rules on a clean run (SUPPORTS) and on mutations: incomplete, not reproduced, a refuting instance, a stock failure not explained, the stock mechanism missing or at a far rate, an exact invariant broken, a weak / under- / over-dosed defect, a negative defect still counted, fetch failed closed |

## 5. Not testable locally (first exercised on the box)

- Every sm_90a number: M0d and stock outputs, the oracle on CUDA, the reproduction of the batch's gate values.
- Stock's JIT, M0d's build in the judge image.
- The real statistics' noise and defect values.
- The CUDA input generator. The rows are the batch's own only if the reproduction check passes.
- The detached start on the VM.
