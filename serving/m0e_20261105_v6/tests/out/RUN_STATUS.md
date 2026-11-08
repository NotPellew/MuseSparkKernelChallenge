# v6 test status (final bytes, `date -u` 2026-11-08 11:22:38-11:30:13 UTC; CPU only, CUDA_VISIBLE_DEVICES empty; one at a time; MEASURED)

- **Runner:** dev-job session `20261108T110825-m0e-v6-fffe8875bc09`, one script, each suite after the previous one.
  MemAvailable was checked before each heavy suite: 16-18 GiB, all at least 10. The logs are beside this file, and
  `suite_summary.tsv` has the raw rows.
- **Sealed afterwards** at 11:30 UTC by `tools/seal_v6.py`: PREREG 612a2c2b..., PINS d3514ac5..., MD5SUMS cce5b6cf...

| suite | result | exit | v5 |
|---|---|---|---|
| stage 1: `check_patch.py --selftest`; `check_patch.py patch.diff`; `tests/make_tree.sh` | PASS; CLEAN, 245,128 / 409,600 B; applies | 0, 0, 0 | same |
| `fixtures_cpu.py` (full) | 89/89 | 0 | 89/89 |
| `prove_device_code.py` | IDENTICAL | 0 | IDENTICAL |
| `dryrun_probe_cpu.py` | OK: path problems [], defects 10/10 caught, mixed True | 0 | OK |
| `test_finalizer.py` | 21/21 | 0 | 21/21 |
| `fixtures_scorer.py` (stage 3) | 82/82 | 0 | 79/79 |
| `fixtures_stage2b.py` | 74/74 | 0 | 67/67 |
| `test_stage2b_arm.py` | 14/14 | 0 | 14/14 |
| `dryrun_flow.py` | 28/28 | 0 | 28/28 |
| `test_stop_plan.py` | 27/27 | 0 | 27/27 |
| `test_idle_guard.py` | 45/45 | 0 | 39/39 |
| `test_operator_paths.py` | 22/22 | 0 | 22/22 |
| `bash -n` (8 files), `ast.parse` (28 files) | no error | 0 | same |
| ruff 0.15.1 `check --select=F401,F821,F823,UP037` (28 files) | All checks passed | 0 | same |

**Other receipts here:**
- `fail_first/S6_*`: the new fixtures on v5's code (md5s shown), then on v6's.
- `kimi_scripts/on_v5`, `on_v6`: Kimi's eight scripts, with only the packet path changed, run against both.
- `rescore_rehearsal3/`: rehearsal 3's real receipts rescored on copies, v5 vs v6.
- `SWEEP.md`: part A, every truthiness test in both scorers; part B, every `.get()` site (v5's sweep on v6's lines).
