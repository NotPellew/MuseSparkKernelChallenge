# M0e report-only job for 8c74d628: built and sealed (written 2026-11-09, `date -u` 14:56 UTC; NOT RUN on the box)

**What it is.** A new packet, separate from the main job (decision F). PREREG.md records Yannic's decisions as relayed:
- build it from the plan;
- run it on its own H200 start once it is sealed and Sol's re-check finds nothing to fix;
- spot under $3/GPU-h, with the numerics-only exemption;
- all four plan answers YES: a 30-GPU-min cap; desk margins; a missing pytest is a finding only; the exemption extends.

**Work scope:**
- dev-job session `20261109T142850-m0e-reportonly-build-411dc8d1ca9e`, CPU only;
- no GPU, VM, `vmctl`, `okc`, network, git writes or sub-agents;
- v1-v16, the reshape packets, the companion directory, the offline add-on and `h200/results/m0e_ops_*` not modified.
  The seal verifies their seals and MD5SUMS.

## 1. Seals (`tools/seal_ro.py`, 2026-11-09 14:55:02 UTC; `tests/out/seal.log`, 36 relations OK)

```
b383537c1e9d8b72a9ff5617129f989b  serving/m0e_reportonly_20261109/PREREG.md
0bd644d48804f288dc2786ca6c366d8a  serving/m0e_reportonly_20261109/PINS.md5
3330b229cc076273bc0068acfae56f69  serving/m0e_reportonly_20261109/MD5SUMS
```

- PINS has 40 lines (the box inputs plus 5 external pins); MD5SUMS covers 48 files.
- `SEAL.json` is the detached receipt.
- `--check` OK.
- `tools/prepare_ops.py` puts these three values into `check_pins.sh` itself.

## 2. Suites on the final bytes (MEASURED; `tests/out/RUN_STATUS.md`, 14:50:37-14:54:40 UTC)

| suite | result |
|---|---|
| syntax / ruff | 35 files / clean |
| test_stop_plan_ro / test_operator_ro / test_idle_guard | 28/28 / 45/45 / 105/105 |
| test_ro_lib | 175/175: 24 scenarios, 11 fail-first mutants, all caught |
| test_summary | 31/31; mutation test: 1,126 mutations, 0 crashes, 0 uncaught (168 value-only whitelisted, with reasons) |
| dryrun_ro_probe_cpu | OK: the packet's own ro_tree.sh, then the real probe code, 0 schema problems |
| desk_margins / ff_summary | OK / both broken summaries fail (2 and 3 fixtures) |
| main results / packet md5s / hygiene | unchanged / unchanged / clean |
| prepare_ops dry run (scratch) | 0 problems; 5,596 sync files, 657 directories, all o+r / o+rx |

**Fail-first** (`tests/out/fail_first_ro_lib.json`; each mutant a copy of the launcher with one known failure pattern):

| mutant | caught by |
|---|---|
| M1 no final reserve | X4 everything at its cap |
| M2 Sol v15 finding 2, second half: a stale `left` cap, not clipped | X4 |
| M10 Sol v15 finding 2, first half: step I/O (mkdir) without a timeout | X8 a hanging mkdir |
| M9 Sol v15 finding 1's pattern: a failed inventory command read as "absent" | X2 the docker inventory fails |
| M3 / M4 scratch or containers deleted by pattern | S0 (the planted foreign scratch / container) |
| M5 / M6 no companion reserve / no teardown reserve | D2b decode hang, launch at S+240 |
| M7 long commands in the foreground (a TERM waits) | T1 a real TERM during the GPU test (26.7 s late) |
| M8 the companion ignores the decode container | X1 the container removal hangs |
| M11 the decode container mounts the whole repo | S0 (K8 mount check) |

**Not counted as a fail-first:** the first M2 variant (plain per-command caps, no absolute clip) passed X3 and X4 on
the real scenarios (MEASURED). Every long cap here is re-derived from the absolute clock and every fixed cap sits inside
a reserve, so that alone cannot overrun. It was replaced by Sol's exact v15 pattern above.

## 3. Budget against the 30-GPU-minute cap (PREREG section 7; durations CLAIMED, bases MEASURED)

| row | GPU-min | $ at $3/GPU-h |
|---|---|---|
| **expected** (S to launch 104 s + launcher 455-650 s + 32 s to STOPPED) | **9.85 to 13.10** | 0.49 to 0.66 |
| every launcher step at its cap | 20.03 | 1.00 |
| bounded rows a-e | 21.58 / 23.73 / 24.48 / 27.00 / 28.00 | 1.08-1.40 |
| **arithmetic ceiling** (the last local command) | **29.50** | 1.48 |

## 4. Desk margins (MEASURED, `desk/out/margins.md`)

| run | clean max bias / bound | clean max excess / bound | smallest defect / bound |
|---|---|---|---|
| t32 | 0.270 | 0.088 | 3.58x (L17.r0, Q-expert) |
| t1024 | 0.607 | 0.130 | 3.38x (L17.r2, Q-expert) |

0 of 200 defects were below their bound. This equals T3's cross-check in v16/STAGES.log.

## 5. Remaining unverified

- **No GPU, container or real-weight run of these bytes:**
  - the decode rows on real weights, their per-item time and the SC6 build in a fresh container (53.5 s MEASURED in the
    main job, not here);
  - whether pytest is importable in the judge image;
  - the companion's CPU files against the real modules, and its GPU file (141 cases, 5-7 min cold CLAIMED).
- **The launcher's control flow is tested only on a host with stubs and a fake clock.** Unverified: real docker
  timeout and kill semantics, `docker rm -f` on a hung GPU process, and the real fetcher under TERM.
- **The narrowed decode mounts** (the packet + the realprobe dir, not the repo) rest on reading realprobe.py: the
  functions used read only its own manifest. They are not executed in a container.
- **Short steps without a timeout (CLAIMED):**
  - the shell's own receipt writes (builtins), covered by the 23 s left in the 200-s cleanup reserve;
  - the session's `date -u` calls in `utc()`, which are the main job's code.
- **A late launch skips the decode step.** After about S+250 to S+290, depending on how long the setup takes (the cutoff
  is S+300), the decode step does not start (a finding); the companion keeps its window. This is by design.
- **The relayed decision time** "~14:45 UTC" is later than the machine clock when the message arrived (13:42 UTC). It is
  probably CET, and is recorded as relayed.
- **Still pending:**
  - Sol's re-check (Yannic's condition for the start);
  - T3's real operator preparation (`tools/prepare_ops.py` into h200/results) and `earliest_utc`;
  - the box state, the 1-h start rate and the price at start.
- **Housekeeping:**
  - dev-job warned that the filesystem has 35.8-36.6 GiB free, and its managed scratch (not this job's) is 95.4 GiB.
  - The safety check blocked one `rm` of this packet's own old test logs. Nothing was deleted; the logs were overwritten
    in place.
