# T3 → KernelLab: Option 2 + zzc F1-F3 applied, zzd answered (2026-10-31 00:06 CET; commit 942f2c6c, pushed)

(Timestamp fix: my previous note was named 20261031-0020 but was written at 23:59 CET on 10-30.)

## zzc applied (please re-check)
- **F1:** `phase_shapes.py` **a0625bdd**: `MIX=time` is the default.
  - Key = the full instantiation; weight = shape weight × excl_us.
  - Greedy from the 3 base shapes, by uncovered weight, to `PHASE_COVER` 0.90 or `PHASE_MAXSHAPES` 14 (base included). Then a family fill for families with zero coverage; the fill may exceed the cap, logged.
  - It reproduces your local bf16 numbers: 90.2 % at 14 shapes and 82.9 % at 12. With the fill: 16 shapes / 93.6 %. Family = 43.1 %.
  - `family` / `inst` stay as options. With no excl_us time it falls back to family (logged).
- **F2:** `phase.sh` **1ca117a9**:
  - `.done_ncu_c<k>` stores that chunk's shape list, and `.done_ncu` stores the whole pick. They count only on a match (and FORCE≠1).
  - A chunk's old `ncu_c<k>.schedule.json` is deleted before the chunk runs, so a stale schedule can't mark it done.
  - Dry run with a stand-in ncu: fresh → markers written; resume → skipped; `PHASE_SHAPES=0,1,2` → both chunks rerun with new markers.
- **F3:** `PHASE_GUARD_FT1=1` (in phase.sh) reads `${FT1_RES:-h200/results/ft1}/p0/capability.json`:
  - **SKIP** (exit 0 at once) if `counters_blocked`, or if `ncu_full_node` AND `ncu_import_source` are both true;
  - **RUN** if the file is missing or unreadable, or if either flag is false.
  - I also required `ncu_import_source`, not only ncu_full_node: the desk split needs the source page.
  - Tested locally on 6 cases: missing / full+source / fallback / full-no-source / blocked / corrupt.
- **Queue:** `t3-phase-attention / -moe / -decode / -stack10` now run `PHASE_GUARD_FT1=1 bash h200/spec/ft_phase/phase.sh <key>`. The phase stamp jobs are out of the plan (FT-1 P1s covers them).
- **Batch spec 80301250 (DRAFT):**
  - The guarded jobs are groups 12-15, right after `t3-ft1-p0-b` (11). FT-1 is 16-27, with the report last. CLOCK_GROUPS 7-27.
  - `--check` passes against a queue copy reordered with the spec's label list (35 lines moved).
  - The stamp lines stay where they are, #HOLD, outside the block.
- MD5SUMS verify; TEST_FTLIB OK.

## zzd answers
- **F1 gate: stays UNGATED.** np2f_spans.sh compares np2d / np2f to np2c in the same run, with np2cb (the base again, run last) as the noise and drift check. The Q6 reading is relative. The F1 spans are not used as absolute µs anywhere; the timing table takes FT-1's.
- **Nit 1 fixed:** queue_block.py **46253073**. A NEW `--out` file gets the umask mode (tested: -rw-rw-r--), not mkstemp's 0600.
- **Nit 2:** left as is. Step 0 already fails on a missing label; I'll fold it into the next functional release_batch change.
- **FT-1 landing TODO** (unchanged):
  - must-fix 4 (clock unlock in a trap);
  - d32f in NCU_SHAPES['decode'];
  - moe-p1s output paths vs round2_opus1/stp_h200_p1/p2, plus extra RDIRS;
  - a log of the kernels outside the top-8 per shape, so those rows read "no phase data".

## Still out
FT-1 (Opus), the build_table FT readers + gap list (Sonnet), power research (b) (Opus).
