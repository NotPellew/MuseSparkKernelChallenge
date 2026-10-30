# ft_phase: the all-kernel PHASE pass (loads / dequant / MMA / epilogue / barriers / atomics / gaps) for ALL 5 problems + decode stack10

T3 builder, 2026-10-30; NOT run yet. Also home of the code FT-2 shares (`ftlib.py`, `ftdrv.py`, `nsys_report.py`, `ftsh.sh`). Measurement only, no okc.
`h200/spec/ft1/` (FT-1) and `h200/spec/ft2/` are the per-operation tables; this pass splits **every kernel** of them into phases.

Keys (one job each): `bf16` r13hybrid, `prefill` hard2b, `attention` hard3, `moe` c1b, `decode` v2bw4 (board file), `stack10`
(`problems/decode_layer/stack/stack10/cand_stack10.py`, md5 1c7a451e, checked against `stack10/MD5SUMS`). Board files are sha256-checked against `h200/BOARD.json`.
Shapes: the clean times (`times`) cover EVERY scored shape (bf16 30, prefill 8, attention 12, moe 6, decode 12, stack10 12). The ncu step runs only at
the shapes `phase_shapes.py` selects (KernelLab zw must-fix 3 + zzc F1, T3 2026-10-31): the smallest, the lower-median and the largest scored shape by
the TASK floor, then (default `MIX=time`) greedily the shape that adds the most uncovered weight x excl_us of the kernel INSTANTIATIONS in `kernels_n.csv`,
until `PHASE_COVER` (0.90) of the total is covered or `PHASE_MAXSHAPES` (14, base included) are picked, then one shape for every kernel family with zero
coverage. `MIX=family` / `MIX=inst` remain as options. Local check on the sm_120 bf16 table (MEASURED, reproduces KernelLab zzc): time 90.2 % at 14
shapes, + family fill = 16 shapes / 93.6 %; family 7 shapes / 43.1 %; inst 20 shapes / 100 %. The pick and its reasoning go to `shapes_sel.list` /
`shapes_sel.txt` and are reused on resume ONLY when `shapes_sel.src` says `auto` (an override is never silently reused, zze N1); every ncu
done-marker stores its shape list and counts only when it matches (zzc F2); `report` counts a chunk only when its marker's shapes lie inside the
current pick and overlap no earlier chunk (zze N2: stale chunks of an earlier pick drop out, a CHUNKS change keeps the data). `PHASE_SHAPES=all`
(or a comma list) overrides. Without `kernels_n.csv` only the 3 base shapes run (logged).
**Window B Option 2 guard** (Yannic t265u, KernelLab zzc F3): with `PHASE_GUARD_FT1=1` the job first reads FT-1's `h200/results/ft1/p0/capability.json`
and exits 0 at once when FT-1's P3 has `--set full` + source (`ncu_full_node` and `ncu_import_source` true: the phase split is then done at the desk from
FT-1's reports) or when the counters are blocked; it runs when the file is missing / unreadable or FT-1 falls back. Queue such a job AFTER `t3-ft1-p0-b`.

## Method (and what is MEASURED vs CLAIMED)
1. **Clean per-kernel time** (`times`): the in-graph duration of each kernel from an `nsys --cuda-graph-trace=node` trace (25 + 3 warm replays per shape,
   spin-marker cutting, same code as FT-2 P2), or FT-2's tables when `h200/results/ft2/<key>/` exists (`REUSE_FT2=1`). MEASURED.
2. **ncu node mode, one launch per kernel node** (`ncu`): `--profile-from-start off --clock-control none --cache-control all --graph-profiling node
   --kernel-name-base demangled --section SourceCounters --section WarpStateStats --section LaunchStats --section SpeedOfLight --import-source yes`
   (SourceCounters carries the warp-stall PC sampling, per-instruction samples by stall reason). ONE process walks its chunk of the selected shapes; a `spin_kernel`
   marker result before each replay cuts the result list into shapes (`ftdrv.py --mode ncu`). Large problems run in `CHUNKS` processes (prefill, decode, stack10: 2).
   Exports `--page raw` and `--page source --print-source sass --csv` (the format of `h200/results/s8d_ncu/sec.sass.csv`).
3. **Phase attribution** (`phase_attr.py`, rules in its docstring): each SASS instruction -> one phase:
   `load` (LDG, LDGSTS, UTMALDG, UBLKCP, cp.async DEPBAR waits) / `smem_load` (LDS, LDSM) / `dequant` (LOP3, PRMT, SHF, IMAD, HMUL2, HFMA2, I2F, F2FP... **inside an MMA main loop**)
   / `mma` (HGMMA, HMMA, IMMA, WARPGROUP.*) / `compute_alu` (ALU of kernels without tensor ops) / `epilogue_store` (STG, STS, STSM, UTMASTG + the post-MMA tail: shuffles, reductions, conversion)
   / `barrier_wait` (BAR, SYNCS mbarrier ops and the `@P BRA` that consumes a `SYNCS.PHASECHK` predicate, NANOSLEEP, MEMBAR, strong-load spin polls, whole wait loops)
   / `pdl_wait` (ACQBULK = griddepcontrol.wait) / `atomics_merge` (RED, ATOM, UBLKRED, REDUX) / `other` (control, address math, prologue, uniform datapath).
   Per kernel also the sample share by **stall reason at any PC** (`reason:barrier`, `reason:long_sb`, ...): a warp stuck at a barrier can show its samples on the NEXT
   instruction, so the stall-reason rows are the PC-independent check of `barrier_wait`.
4. **Phase microseconds** = sample share x the kernel's clean time (step 1). Label on every row: **"ncu-proportion x clean time"**. ncu's own duration is printed
   (`kernel_stats_*.csv`, `ncu_dur_us_NOT_TIMING`) and never used as a time. The split is **CLAIMED-proportional**: samples are warp-weighted (producer warps idling in a wait
   loop add `barrier_wait` samples while the consumers compute), not time-weighted. `dequant` is an upper bound for pure weight decode (address IMAD / SHF are in it).
   Kernels with < 300 samples are flagged `LOW` (short kernels: few samples, noisy shares).
5. **Stamps where they exist** (`phase.sh <decode|stack10|moe> stamp`, existing scripts, existing shapes): decode = stack9 stamp build `problems/decode_layer/stack/stamp/cand_s9_stamp.py`
   via `stamp_drv.py` + `stamp_sum.py` (T1 / T2 / T4 / T8 / T16 sliding; stack10 = stack9 + a HOST-only smem change, device code identical, so the stack9 stamps stand for both; clock-stability rule exit 4 kept);
   MoE = `problems/moe_w4a16/round2/stp_run.py` (c1b STP stamps, bs 1 / 8 / 16, `STP_PROC=ft`, 40 rounds: writes `stp_h200_pft.json`, does not touch p1 / p2 / gate_c1.txt). Shapes outside these sets have ncu-proportion only.

## Pre-registered reading (before any data)
- **A phase number is a claim only with its test**: for the kernels that have stamps (decode sk2 / moe_fused at T1 / T8 / T16, MoE bs 1 / 8 / 16) compare the stamp phase times with the ncu-proportion
  phases of the same kernel: agreement within **15 percentage points of the kernel time per phase** = "ncu-proportion adequate for this kernel family"; a larger disagreement = only the stamps are trusted
  for that family and the ncu rows are descriptive. (No claim on kernel families without stamps beyond "where the resident warps' cycles go".)
- **Sanity per kernel**: samples >= 300 (else `LOW`); `other` share is reported - above 50 % the phase table is weak for that kernel (the real sk2 export has 47 % `other`, mostly branches/ISETP/prologue); phases partition the samples (unit-tested).
- **Quantity to act on**: per shape the table lists, for each kernel, `phase_us` next to the gap rows from the node trace (launch gaps between kernels); the shape total row sums phases over kernels
  (`phase_agg_*.csv`). Compare with FT-1/FT-2 `excess_us`: a phase is worth a lever only if its microseconds exceed the noise band of the problem (decode 1 %, bf16 1 %, MoE 2 %, attention 2 %, prefill 3 % of the shape time).
- ncu runs are standalone (cold L2 before every node, no PDL overlap): `mma` share of a node here is the share inside the node, not the replay.

## Run
`bash h200/spec/ft_phase/phase.sh <key> [warm,times,ncu,report | stamp]`   env `OUT` (default `h200/results/ft_phase/<key>`), `CHUNKS`, `WARM=0`, `REUSE_FT2=0`, `FORCE=1`, `NCU_TIMEOUT`, `MIX=time|family|inst`, `PHASE_COVER`, `PHASE_MAXSHAPES`, `PHASE_SHAPES`, `PHASE_GUARD_FT1`.
Decode / stack10 / moe: queue AFTER the window's decode warm-up (`t3-dab-warm-b`; the first prepare after a VM start is cold, 267 s, and takes the O1 / RR fallback) - `phase.sh` also runs its own `warm` pass.
ncu-blocked boxes: the job records `ncu COUNTERS BLOCKED` and exits (the nsys times are still written).

## Outputs per key (`h200/results/ft_phase/<key>/`)
`phase_<key>_c<N>.csv` (long: kernel x phase and kernel x stall reason: samples, shares, exec share, phase_us, top stalls), `phase_<key>_c<N>.md` (one table per shape: kernels in launch order with phase us, gap rows), `phase_agg_*.csv`, `kernel_stats_*.csv`,
`ncu_c<N>.ncu-rep` + `.raw.csv` + `.sass.csv`, `kernels_n.csv` / `gaps_n.csv` / `shapes_n.csv` (clean times), `stamp_s9/` or `stp_h200_pft.json` (stamp pass).

## Tests
`.venv-judge/bin/python h200/spec/ft_phase/test_ftlib.py` (includes `test_phase_attr.py` and `test_phase_shapes.py`: base pick, time / family / inst cover, family fill, cap, tie-break, missing shapes): synthetic SASS with every rule, the try-wait predicate-consumer rule, wait-loop rule, the real
`h200/results/s8d_ncu/sec.sass.csv`, end-to-end `phase_report.py`.
