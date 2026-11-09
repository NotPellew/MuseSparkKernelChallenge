# Report-only packet v2: suites on the final bytes (MEASURED, `suite_summary.tsv`, 2026-11-09 16:08:58-16:14:50 UTC)

**Where:** dev-job session `20261109T155616-m0e-reportonly-v2-build-e0f9f47cdc57`, runner `tests/run_suites.sh`, CPU only,
`-I -B` and `PYTHONDONTWRITEBYTECODE=1`.

**Memory:** MemAvailable was at least 17 GiB at every heavy suite's start (`mem_gate.log`; the rule is 10 GiB).

**Unchanged across the run:**
- this packet's md5s (52 files);
- the first packet's (82 files; its MD5SUMS verifies);
- the main job's results (118 files).

| suite | result |
|---|---|
| syntax / ruff | 38 sh + py files parse / All checks passed |
| test_stop_plan_ro / test_operator_ro / test_idle_guard | 28/28 / 45/45 / 105/105 |
| test_ro_lib | **227/227**: 28 scenarios (checks K1-K9), 13 fail-first mutants, all caught |
| test_summary | **68/68**: 67 fixtures, plus the mutation test (below) |
| dryrun_ro_probe_cpu | OK: ro_tree.sh; 2 items, 128 launches; v2 schema; configs verified from their sealed md5s |
| desk_margins / inventory | OK / INVENTORY OK (141 + 72 ids from the companion's sealed collection log) |
| **sol_repros_on_first_packet** | rc 1, as required: **0 of 11 reproductions hold**; the 2 controls hold |
| **sol_repros_on_v2** | rc 0: **11 of 11 hold**, 2 of 2 controls |
| fail_first_v2_mutants (M15-M22) | 10/10: every mutant caught by its named fixture; the real bytes pass them |
| ff_summary (old broken-summary controls) | cleanup flag only: 6 fixtures fail (Y25, Y26, H1, H3, H4, H5); lax item schema: 3 fail (Y10, Y23, Y27); 0 tracebacks |
| hygiene | 0 `__pycache__`; 0 files without o+r or directories without o+rx |

**The mutation test** (test_summary):
- 1,179 mutations;
- 1,035 change the status or the findings;
- 144 are value-only changes, whitelisted with 12 named reasons and no blanket log exemption;
- 0 crashes, 0 uncaught.

**After the run:**
- **The seal** (16:15:10 UTC): 44 relations OK, 0 failed; `--check` OK.
- **Sol's reproductions again on the sealed bytes:** 11/11 hold. With the configs drifted, `check_pins` on the real
  sealed PINS returns rc 1 (`sol_repros_on_v2_postseal.log`).
- **`tools/prepare_ops.py`, dry run into dev-job scratch:** 0 problems. 5,600 sync files and 657 directories, all o+r /
  o+rx. `check_pins.sh` ALL_PINS_VERIFIED, the sync sha256 list verifies, and the sync list has no DECISIONS, REPORT,
  tests/out, h200/results or first-packet entry.
