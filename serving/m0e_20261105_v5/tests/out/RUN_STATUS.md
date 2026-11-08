# v5 test status (final bytes, `date -u` 2026-11-08 10:19:59-10:26:33 UTC; CPU only, CUDA_VISIBLE_DEVICES empty; one at a time; MEASURED)

Resumed 2026-11-08 10:06 UTC after Yannic's pause of 2026-11-06 ~10:00 UTC. The pause note this file held is superseded:
every item it listed as unrun has now run (REPORT.md section 2).

- **Runner:** dev-job session `20261108T100758-m0e-v5-resume-9a43dc0453ff`, one script, each suite after the previous one.
  MemAvailable was checked before each heavy suite: 21-22 GiB, all at least 10. The logs are beside this file, and
  `suite_summary.tsv` has the raw rows.
- **Sealed afterwards** at 10:26 UTC by `tools/seal_v5.py`: PREREG 2523f47f..., PINS f4048888..., MD5SUMS 3ed19b0c...

| suite | result | exit | v4 |
|---|---|---|---|
| stage 1: `check_patch.py --selftest`; `check_patch.py patch.diff`; `tests/make_tree.sh` | PASS; CLEAN, 245,128 / 409,600 B; applies | 0, 0, 0 | same |
| `fixtures_cpu.py` (full) | 89/89 in 74 s | 0 | 89/89 |
| `prove_device_code.py` | IDENTICAL | 0 | IDENTICAL |
| `dryrun_probe_cpu.py` | OK: path problems [], defects 10/10 caught, mixed True | 0 | OK |
| `test_finalizer.py` | 21/21 | 0 | 21/21 |
| `fixtures_scorer.py` (stage 3) | 79/79 | 0 | 75/75 |
| `fixtures_stage2b.py` | 67/67 | 0 | 60/60 |
| `test_stage2b_arm.py` | 14/14 | 0 | 14/14 |
| `dryrun_flow.py` | 28/28 | 0 | 28/28 |
| `test_stop_plan.py` | 27/27 | 0 | 27/27 |
| `test_idle_guard.py` | 39/39 | 0 | 33/33 |
| `test_operator_paths.py` | 22/22 | 0 | 22/22 |
| `bash -n` (8 files), `ast.parse` (28 files) | no error | 0 | same |
| ruff 0.15.1 `check --select=F401,F821,F823,UP037` (28 files) | All checks passed | 0 | same |

**Other receipts here:**
- `fail_first/S_*`: the new fixtures on v4's code (md5s shown), then on v5's.
- `kimi_adversarial/on_v4`, `on_v5`: Kimi's three scripts, with only the packet path changed, run against both.
- `rescore_rehearsal3/`: rehearsal 3's real receipts rescored on copies.
- `SWEEP.md`: every `.get()` site in both scorers.
