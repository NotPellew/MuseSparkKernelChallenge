# M1: MoE math (window B, Q2): Nsight Compute on c1b WGS at bs32 and bs256

Question (Yannic Q2 / KernelLab 30zi §2): where does the MoE consumer stage loop spend its time? How many vector ops go into the
dequant of one NVFP4 word, and are the consumer warps issue/ALU-bound or waiting (weights, tensor core, smem)? This decides idea 1
(fragment-native repack in prepare(), ceiling ~5/20 of the dequant ALU) and idea 3 (scale-table lookup) with data instead of the
static SASS count. Hypotheses are claims until measured.

Arm: `bash h200/spec/m1/m1.sh` (one exclusive box job, ~6 min warm; queue label `t3-m1-b`). Candidate: the MoE board file, UNCHANGED,
`h200/candidates/moe_w4a16/board1030_c1b/cand_push_c1b.py` md5 832a2eae (the same bytes as `problems/moe_w4a16/unitready/`).
One WGS module (`MAIN_DEFINES`, OKC_WGS=1) serves every M > 16: `moe_fused<false>` = bs32, `moe_fused<true>` = bs128/256.
`m1_drv.py` only skips building the TINY/TINY2/MID modules (never launched at M > 16); the WGS module is the file's own build.

## What runs
1. `m1_drv.py --mode time` at bs32 and bs256: reference-checked, CUDA-graph timed (read-only flush, `torch.sum` over 512 MB), context
   times + the output check. Also compiles/caches the module before ncu.
2. ncu per bs, `--clock-control none` (MANDATORY: default `base` underclocks this box to ~1455 MHz), `--cache-control all`,
   `--profile-from-start off`, `--kernel-name regex:moe_fused`, 3 launches (each after a 512 MB read-only flush from the driver; ncu's
   cache control additionally invalidates L2 before every replay pass), `--import-source yes` (c1b is built with -lineinfo),
   `--warp-sampling-interval 0` (finest), sections LaunchStats, Occupancy, SpeedOfLight, InstructionStats, WarpStateStats,
   SchedulerStats, SourceCounters (= per-instruction executed counts and per-PC stall samples). Fallback if the per-PC stall columns
   are missing: the same with `--set full` (what earlier jobs used).
3. `ncu -i ... --page source --print-source sass --csv` -> `m1_loops.py` -> `summary.txt`. Case: the judge seeds of the scored MoE
   shapes (`reference.generate_input(bs, "ep8", seed=..., dist="normal")`).

## Outputs (`h200/results/m1_moe_ncu/`)
`summary.txt` (the table; written after every step), `bs32.ncu-rep`, `bs256.ncu-rep`, `bs*.sass.csv`, `bs*.details.txt` (WarpStateStats /
SchedulerStats / InstructionStats text), `bs*.raw.txt` (duration, `sm__cycles_elapsed.avg.per_second` = the clock ncu really ran at, grid,
registers, smem), `time_bs*.log`, `clk_*.csv` (nvidia-smi 100 ms clock log), `stamp.txt`.

`summary.txt`, per ncu result: whole-kernel stall mix; the "stage loops" (innermost backward-branch loops containing HGMMA/HMMA; in the
static SASS `dev/research/moe_math_2026-10-30/sass_loops.py` finds 8 copies of a 324-instruction loop: 64 HMUL2, 16 HGMMA, 16 PRMT,
80 LOP3, 53 IMAD, 33 SHF, 8 LDS per iteration of 16 words) pooled: share of kernel samples / instructions; static mix of the largest loop
and ops/word; the dynamic mix (warp-instr executed); stall reasons; stall samples by opcode class
(WEIGHT_WAIT = mbarrier SYNCS + spin branches, TENSOR = HGMMA/WARPGROUP, SMEM = LDS, ALU_ISSUE = everything else incl. HMUL2/int);
the top opcodes by samples with their dominant stall reasons.

## Pre-registered reading (fixed before the run; advisory, KernelLab decides)
Let L = pooled stage loops, per bs. "ALU share" = ALU_ISSUE class of L's stall samples.
1. Static check: vector ops (LOP3+PRMT+SHF+IMAD+HMUL2) per word = 15.4 (324-instr loop, 64 HMUL2/4 = 16 words). A different number means the
   loop found is not the consumer stage loop or the codegen differs: say so, do not interpret further.
2. bs256 ALU share >= 50 % AND L holds >= 50 % of the kernel's stall samples: the consumer is issue/ALU-bound at bs256 -> idea 1 (repack) and
   idea 3 (scale table) are worth a desk SASS prototype; ceiling = (share of L's executed instructions that are NOT the dequant core
   LOP3/PRMT/SHF/IMAD, HMUL2, HGMMA, LDS: i.e. LEA/IADD3/VIADD/uniform/branch/other) x ALU share x L's share of the kernel x kernel time.
3. bs256 WEIGHT_WAIT + TENSOR >= 50 % of L: the math is hidden behind the stream / tensor core at bs256 -> ALU ideas lose; the 10 us
   no-math delta (V1-V2, MEASURED job 0653) then comes from something else (issue contention with the producer warps, not the loop's ops).
4. bs32 WEIGHT_WAIT >= 40 %: weight-wait dominates at bs32 (consistent with 'not math-bound' at T <= 16 MEASURED earlier) -> no ALU idea
   for bs <= 32.
5. Differences between bs32 and bs256 stall mixes below 5 points are not findings (3 launches each, sampling noise; per-launch blocks are
   printed separately, check that they agree).
6. If `sm__cycles_elapsed.avg.per_second` in `bs*.raw.txt` is far below the nvidia-smi clock in `clk_bs*.csv`, ncu did not run at the real clock: report, do not
   use stall shares for timing statements.
Not in scope here (cheap follow-up if the above says ALU-bound): the probe_h5 alu/mma arms of 0527 (not rebuilt; not needed to read the table).

## Local checks done (this PC, sm_120, no ncu counters, no WGS build)
`m1_loops.py` was run on a real H200 `sass.csv` from an earlier job (`h200/results/s8d_ncu/sec.sass.csv`, other kernel: parses, finds loops,
the class split adds up); `m1_drv.py` compiles (py_compile) only. The ncu command line, the WGS module run and the driver were NOT executed
locally (WGS kernel needs sm_90a, ncu counters are blocked for non-root). Risk list in HANDOFF.md.
