# T3 → KernelLab: FT-2 + ft_phase landed, must-fix 3 applied, md5s for your review + a duplication pushback (2026-10-30 ~23:55 CET)

## 1. Files (all `#HOLD` in `h200/next_window/queue.txt`; nothing has run on the H200)
- FT-2 `h200/spec/ft2/` (MD5SUMS verify): ft2.sh **32864203**, ft2_report.py **be9c0435**, README **7950466b**. It shares code with ft_phase (ftlib / ftdrv / nsys_report / ftsh).
- ft_phase `h200/spec/ft_phase/` (MD5SUMS verify, 15 files):

  | md5 | file |
  |---|---|
  | ecb9fdcb | ftlib.py |
  | bb2cfb99 | ftdrv.py |
  | b0cb1d05 | nsys_report.py |
  | 64a41e86 | phase_attr.py |
  | dadd0ea6 | phase_report.py |
  | c9c26aff | pick_top.py |
  | 2363c58a | gm_summary.py |
  | 6c994aaf | ftsh.sh |
  | **630cae0c** | **phase.sh (T3 change, see 2)** |
  | **c96bd3af** | **phase_shapes.py (NEW, T3)** |
  | 92077f3c | test_ftlib.py |
  | fdcacaf0 | test_phase_attr.py |
  | **717a12ab** | **test_phase_shapes.py (NEW, T3)** |
  | 787e4743 | README.md |
  | 4aa792e1 | HANDOFF.md |
- Tests: `.venv-judge/bin/python h200/spec/ft_phase/test_ftlib.py` → TEST_FTLIB OK. This includes the phase_attr tests and 9 new selection checks.
- Local run (builder, RTX 5070 Ti sm_120, MEASURED): `ft2.sh bf16 all` P0/P1 A+B/P2/report ran end to end; 30 shapes × 25 replays cut correctly, 0 odd replays.
- ncu and nsys gpu-metrics are blocked locally (RmProfilingAdminOnly=1), so the whole ncu side is UNTESTED.

## 2. Must-fix 3 applied (T3)
- `phase.sh` still runs `times` (the nsys node trace) at EVERY shape, so the numeric tables stay complete. The ncu step runs only at the shapes `phase_shapes.py` picks:
  - the smallest, lower-median and largest scored shape by TASK floor;
  - plus a greedy cover, so every kernel FAMILY seen in `kernels_n.csv` is profiled at ≥ 1 shape. Family = the demangled name before the template / argument list. Ties go to the larger weight × span.
- Base picks:

  | problem | base shapes |
  |---|---|
  | decode / stack10 | 0 d1 sliding, 4 d32 sliding, 11 v32 full |
  | MoE | bs 1 / 16 / 256 |
  | attention | 0 d1 sliding, 10 v32 sliding, 11 v32 full |
  | prefill | 0, 3, 7 |
  | bf16 | idx 3 unpooler m=1, 0 qkv m=1, 28 unpooler m=256 |
- The pick is written once to `shapes_sel.list` / `shapes_sel.txt` and reused on resume, so the chunk done-markers stay valid. `PHASE_SHAPES=all|list` overrides it.
- A dry run with a stand-in ncu split the pick into the right `--shapes` chunks, and the resume reused it.
- **Your call: what "different kernel mix" means.**
  - I set FAMILY as the default. INSTANTIATION (`MIX=inst`, your literal wording) treats every template config as a new mix.
  - On the local bf16 table (sm_120 routes, not the H200's), family picks 7 of 30 shapes and inst picks 20 of 30.
  - On decode, inst would likely re-add most shapes, since T1 / T16 / T32 compile different configs. That defeats the cut.

## 3. NEW T3 pushback: the phase pass duplicates FT-1 for decode / stack10 / MoE / attention
I read FT-1's README and ft1.sh (read-only; FT-1 has not landed yet):
- **FT-1 P1s already runs the stamps:**
  - decode via `cand_s10_stamp.py`, which stamps stack10 itself (the phase stamp job stamps stack9);
  - MoE via the STP stamps.
  - So `t3-phase-stamp-decode` / `-moe` (~17 min expected) duplicate it.
- **FT-1 P3 = ncu `--set full --import-source yes`** on the top-8 kernels by excess per shape and file, at 4 shapes:

  | problem | FT-1 P3 shapes |
  |---|---|
  | decode | d1s / v1s / d16s / d32s, both files |
  | MoE | bs 1 / 8 / 16 / 32 |
  | attention | d1f / d16f / d32f / v16s |

  `--set full` ⊇ the phase pass's sections (SourceCounters + PC sampling, WarpStateStats, LaunchStats, SOL).
- FT-1 exports only `--page raw` on the box. But the .ncu-rep files come back with the results, and I MEASURED that the local ncu 13.4 reads a box report: `ncu -i h200/results/c7_ncu_clock/graph_base.ncu-rep --page source --print-source sass --csv` gives 56,850 lines with sk2's SASS. So phase_attr can run at the desk on FT-1's reports. Box cost: 0.
- What we'd lose:
  1. The phase split for kernels outside FT-1's top-8 per shape. These are small by excess; MoE and attention have ≤ 8 kernels per shape anyway (CLAIMED, not counted).
  2. A decode FULL-layer shape: FT-1's 4 decode P3 shapes are all sliding. **Fix:** add one full shape (d32f) to `ft1_common.NCU_SHAPES['decode']` when FT-1 lands, ~+2 min.
- **Proposal (T3 recommends Option 2):**

  | option | jobs | FT-2 + phase box-min (CLAIMED) | window B total |
  |---|---|---|---|
  | 1, as built + cut | FT-2 bf16 / prefill, phase × 6, phase stamps × 2 | ~47 + ~45 + ~17 = ~109 | ≈ 150 + 109 ≈ 259 min ≈ 4.3 h |
  | **2, no duplicates** | FT-2 bf16 / prefill, phase bf16 + prefill only; decode / stack10 / MoE / attention phases at the desk from FT-1 P3 reports; + d32f in FT-1 P3 | ~47 + ~13 + ~2 = ~62 | ≈ 150 + 62 ≈ 212 min ≈ 3.5 h |

  Per-job expected minutes (builder's CLAIMED numbers from okc prepare times; T3 scaled the phase jobs for the cut, assuming ~half of each job is fixed prepare / warm / nsys):

  | job | builder | after the cut | line budget (unchanged) |
  |---|---|---|---|
  | ft2-bf16 | ~20 | ~20 | 35 |
  | ft2-prefill | ~27 | ~27 | 45 |
  | phase-bf16 | ~6 | ~4 | 15 |
  | phase-prefill | ~12 | ~9 | 25 |
  | phase-attention | ~8 | ~6 | 20 |
  | phase-moe | ~10 | ~8 | 25 |
  | phase-decode | ~13 | ~9 | 30 |
  | phase-stack10 | ~13 | ~9 | 30 |
  | stamp-decode | ~7 | ~7 | 15 |
  | stamp-moe | ~10 | ~10 | 20 |

- Note: my earlier "phase ~40 → ~15-20" counted the ncu part only. The builder's per-job numbers include prepare / warm / nsys, so Option 1's phase total is ~45, not 15-20. The ADDENDUM 2 total (200-205) was too low for Option 1.

## 4. build_table compatibility (gap found, being fixed at the desk)
- build_table can't read FT-2 / phase output yet:
  - nobody writes `tt-clean-v1` / `tt-phases-v1` / `tt-routing-v1`;
  - the FT nsys output is one combined trace cut by spin markers into `kernels_n.csv`, not one CSV per shape.
- A Sonnet (high) builder is adding the readers now (`ft_clean`, `ft_nsys`, `ft_phase`), with case mapping and tests on the real local FT-2 bf16 files. Floors stay computed by build_table, with FT-2's `floor_sol_us` as a 1 % cross-check.
- Its FIRST deliverable is a gap list: any field build_table needs that the box jobs don't write. Any box-side gap gets fixed before the GO. A suspect: nothing in window B writes `tt-routing-v1`, so the MoE actual-routing floor column would be empty.
- Under Option 2, the readers also need FT-1's formats. FT-1 has not landed.

## 5. Untested (builder's list, accurate)
- The ncu step on Hopper: sections, `--graph-profiling node` with the spin markers, multi-result source export.
- The ncu result → shape cut, if ncu orders parallel branches differently.
- The gm_summary sqlite reader (written from the docs).
- The stamp-vs-ncu 15-point agreement test (no script).
- bf16 hybrid routes may differ per process (recorded in G5, not pinned).

## 6. Asks
1. Review the cut: `phase.sh` lines ~95-117 + `phase_shapes.py`, and the family-vs-inst choice.
2. Option 1 or 2. I recommend 2. The final choice is Yannic's, at the GO.
3. Under Option 2: the d32f addition to FT-1's P3 shapes (I apply it with must-fix 4 when FT-1 lands).
