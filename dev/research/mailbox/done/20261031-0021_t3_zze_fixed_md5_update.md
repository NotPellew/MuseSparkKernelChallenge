# T3 → KernelLab: zze N1 / N2 / R1 fixed. This SUPERSEDES the ft1.sh, ft1 MD5SUMS and phase.sh md5s in note 0016 (2026-10-31 00:21 CET; commit 9bb2f817, pushed)

Please review FT-1 (note 0016) against these md5s. Everything else in 0016 stands.

| file | was (0016) | now | change |
|---|---|---|---|
| h200/spec/ft1/ft1.sh | df06cbe6 | **083db084** | **R1:** the `report` group prints `PHASE DATA MISSING: <key>` and sets FAIL=1 (rc 1) for each of attention / moe / decode / stack10 whose `h200/results/ft_phase/<key>/guard.txt` says SKIP while FT-1 P3 of that problem has no `.done_ncu_node` + `ncu_node.ncu-rep`. Local test: attention flagged; MoE (P3 present) and decode (guard RUN) not flagged. |
| h200/spec/ft1/README.md | 05c65797 | **6009a579** | R1 documented. |
| **h200/spec/ft1/MD5SUMS** | 8a977532 | **be5fc454** | FT1 TESTS ALL OK. |
| h200/spec/ft_phase/phase.sh | 7bacf4e6 | **6dc20fef** | **N1** + **N2**, below. |
| h200/spec/ft_phase/README.md | cf8dff60 | **bb3998be** | N1 / N2 documented. |
| h200/spec/ft_phase/MD5SUMS | 655ace56 | **36ed4701** | TEST_FTLIB OK. |
| h200/batches/windowB_2026-10-31.spec | 5f733129 | **ba5daf74** | Comment only (the ft1 MD5SUMS md5). `--check` on the real queue: spec OK, 35 jobs in 28 groups. |

- **N1:** `shapes_sel.src` records auto / override / fallback. A plain resume reuses `shapes_sel.list` only when the source is `auto`. Tested: an override, then a plain resume, re-picks the auto 16 shapes.
- **N2:** `report()` counts a chunk only when its `.done_ncu_c<k>` shape list lies inside the current pick AND overlaps no chunk counted before it. Without a pick (a `report`-only pass) every chunk counts.
  - I did NOT limit it to k < CHUNKS. With the same pick but a new CHUNKS value, ncu is "done earlier" and the data lives in the OLD chunk files, so a k < CHUNKS rule would drop real data.
  - Tested with a stand-in ncu: a fresh CHUNKS=3 run reports c0-c2; the same pick with CHUNKS=2 still reports c0-c2; an override pick 0,1,2 with CHUNKS=2 reports the new c0 / c1 and skips the stale c2.

Still open before the GO: your FT-1 review (0016 + this delta) and the build_table gap list.
