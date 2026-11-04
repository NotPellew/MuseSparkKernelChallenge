# Gate measurement (`serving/m0_20261104_gate/`): step 1 of option 1, report only

Built 2026-11-04 17:05 to 17:35 UTC (`date -u`) by the implementation sub-agent for T3, on the dev PC only: no VM, no
`okc`, no git write, no install, no child agent, no sm_90a execution. The frozen module (36e9d2b9), the patch (d3dc7926),
`serving/release_m0d_20261104/` and every earlier seal and result are untouched. **Rules: `PREREG.md`** (sealed in
`PINS.md5`, which the launcher checks first). Background: `serving/m0_20261104_realprobe/DIAGNOSIS_fallback.md`.
Labels: MEASURED / CLAIMED.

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
  | 0 | SUPPORTS THE FIX |
  | 1 | DOES NOT SUPPORT THE FIX (incl. not reproduced): T3 stops, goes to Yannic |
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

  CLAIMED size about 10 MB. No weight byte is written there.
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
| `PREREG.md` | the sealed rules | in `PINS.md5` |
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
(`tests/out/fixtures_cpu.log`). Covers:
- the statistic code against exact BF16-grid answers;
- the planted-defect wiring through the frozen module's own rebuild and `_run` (stub kernel), with the qualification's
  bump rule checked against an independent re-implementation;
- the summary's rules on a clean stand-in run (SUPPORTS) and on mutations: INCOMPLETE (missing item, truncated table,
  killed stage, missing case); DOES NOT SUPPORT (not reproduced, unexplained M0d failure, unexplained stock failure, no
  stock mechanism, weak defect); fetch failed closed;
- the transfer cap: the real plan is refused under a 1 GB cap before any request; a fake server enforces the cap exactly;
- pins and static checks.

## 5. Not testable locally (first exercised on the box)

- Every sm_90a number: M0d and stock outputs, the oracle on CUDA, the reproduction of the batch's gate values.
- Stock's JIT, M0d's build in the judge image.
- The real statistics' noise and defect values.
- The CUDA input generator. The rows are the batch's own only if the reproduction check passes.
- The detached start on the VM.
