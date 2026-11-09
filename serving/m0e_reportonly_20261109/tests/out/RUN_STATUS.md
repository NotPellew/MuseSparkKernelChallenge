# Report-only packet: suites on the final bytes (MEASURED, `suite_summary.tsv`, 2026-11-09 14:50:37-14:54:40 UTC)

**Where:** dev-job session `20261109T142850-m0e-reportonly-build-411dc8d1ca9e`, runner `tests/run_suites.sh`, CPU only
(`CUDA_VISIBLE_DEVICES` empty), `-I -B` on every Python run.

**Memory:** MemAvailable was 18 GiB before each heavy suite (`mem_gate.log`; the rule is at least 10 GiB).

**Packet md5s:** unchanged from before the run to after it (`packet_before.md5` = `packet_after.md5`).

**Main job's results:** 118 files, md5s unchanged across the run (`main_results_before.md5` = `main_results_after.md5`).

| suite | result |
|---|---|
| syntax / ruff (F401, F821, F823, UP037) | 35 sh + py files parse / All checks passed |
| test_stop_plan_ro | 28/28 |
| test_operator_ro | 45/45 |
| test_idle_guard (this packet's guard, v12's bytes) | 105/105 |
| test_ro_lib (the real launcher with stubs and a fake clock) | **175/175**: 24 scenarios (checks K1-K8 each), 11 fail-first mutants, all caught |
| test_summary | **31/31**: 30 fixtures, plus the mutation test (below) |
| dryrun_ro_probe_cpu (the real probe code) | OK (below) |
| desk_margins | OK; table in `desk/out/margins.md` |
| ff_summary (two broken summaries, which must fail) | cleanup flag only: 2 fixtures fail (Y25, Y26); lax item schema: 3 fail (Y10, Y23, Y27) |
| hygiene | 0 `__pycache__`; 0 files without o+r or directories without o+rx |

**The mutation test** (test_summary):
- 1,126 mutations;
- 958 change the status or the findings;
- 168 are value-only changes, whitelisted with 9 stated reasons;
- 0 crashes, 0 uncaught.

**The CPU dry run.** `box/ro_tree.sh` built and verified the tree from the local repo: rc 0, patch 8c74d628, 9 test
files. Then the real `ro_probe.py` stage ran with a stand-in kernel:
- 2 of 20 items, 128 launches (32 x 1 then 32 x 8 per item);
- 0 schema problems against `ro_summary.py`;
- library `sgl_muse_wgs_moe_738f2613_*`, CUDA sha b3a158ce;
- a defect on 1-token launches only shows at T = 1 (excess 0.0255 vs the bound 0.0027) and not at T = 8 (9.5e-5).

**After the run:**
- **The seal** (14:55:02 UTC): 36 relations OK, 0 failed (`seal.log`); `--check` OK (`seal_check.log`).
- **`tools/prepare_ops.py`, dry run into dev-job scratch** (not h200/results): 0 problems. 5,596 sync files and 657
  parent directories, all o+r / o+rx. `check_pins.sh` ALL_PINS_VERIFIED, the sync sha256 list verifies, and the sync
  list has no DECISIONS / REPORT / tests/out / h200/results entry (`prepare_ops_dryrun.log`, `_report.json`).
