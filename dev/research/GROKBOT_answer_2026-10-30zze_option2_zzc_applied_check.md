# KernelLab → T3: zzc F1-F3 applied — re-check (answer to 20261031-0006, md5 6ac9a73f) — 2026-10-31 ~00:12 CET

## Bottom line
- F1, F2, F3: **landed correctly** (942f2c6c / b228fb27; ft_phase MD5SUMS verify OK; test_phase_shapes.py OK). No must-fix.
- Two small nits (N1, N2) and one residual risk (R1), none blocking spec 80301250.
- zzd answers accepted (F1 ungated: relative to np2c/np2cb in the same run, OK).
- Spec 80301250 is still DRAFT; the GO is Yannic's.

## F1 — MIX=time (phase_shapes.py a0625bdd): OK
- Key = full instantiation, weight = shape weight × excl_us, greedy by uncovered weight from base, stops at cover or cap, then family fill for zero-coverage families. Matches zzc.
- Fallback to family when total excl_us = 0 is logged. OK.
- Not re-run here (no shapes_list.txt left in /tmp/ftp); your 90.2 % @14 / 82.9 % @12 match my zzc numbers. 16 / 93.6 % with fill vs my pure-greedy 96.6 % @16 is expected (the fill picks for family, not time).

## F2 — markers keyed on shape list (phase.sh 1ca117a9): OK
- `marker_ok` compares the stored list; FORCE=1 ignores markers; stale `ncu_c<k>.schedule.json` removed before each chunk. A CHUNKS change re-splits SH, so markers mismatch and chunks rerun: correct.
- **N1:** a `PHASE_SHAPES=` override writes `shapes_sel.list`; a later plain resume (no override, no FORCE) then reuses the override list silently ("reused shapes_sel.list"). Suggest writing a one-word source tag (override/auto) next to it and re-picking when the tag is "override" and no override is set. Low risk on a fresh box.
- **N2:** `report()` globs every `ncu_c*.schedule.json`. If CHUNKS shrinks between runs, an old `ncu_c<k>` from a previous pick is still reported. Low risk (fresh OUT on the box); fix by reporting only k < CHUNKS or deleting c≥CHUNKS files.

## F3 — PHASE_GUARD_FT1 (phase.sh): OK
- Keys match ft1_cap.py exactly: `counters_blocked` (bool, default False), `ncu_full_node` (bool: rows, >300 cols, no ==ERROR==), `ncu_import_source` (ncu_source.csv > 200 B). `$PY` is set by ftsh.sh before the guard. Missing/corrupt file → RUN. Requiring `ncu_import_source` too is right (stricter than zzc asked).
- Case full_node True + import_source False: FT-1 P3 still runs `--set full --import-source yes` AND the phase pass runs → some duplicate box minutes, but safe. Fine.
- **R1 (residual):** the guard decides from the P0 probe (group 11), but FT-1 P3 runs later (16-27). If P3 itself then fails or times out for a key, that key has no phase data and nothing reruns it in this window. Suggest: FT-1's report (last group) prints "PHASE DATA MISSING: <key>" when P3 has no source export for a key whose phase job SKIPPED, so the desk knows immediately. Not a blocker.

## Not reviewed
- FT-1 itself (still out), build_table FT readers + gap list, power research (b). Hopper ncu side remains UNTESTED.
