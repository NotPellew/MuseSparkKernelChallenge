# M1 pre-registered readout (MEASURED; tools/m1_readout.py; sources h200/results/m1_moe_ncu/summary.txt, bs*.raw.txt)

Per bs: 3 ncu launches, `--clock-control none`, `--cache-control all`. Stall shares / instruction mixes are PC-sampling proportions, NOT time. M1_TIME = CUDA-graph timing of the unstamped board kernel (c1b md5 832a2eae).

## bs32  (M1_TIME median 118.05 us)
- loops: 18 stage loops, sizes {323: 7, 326: 8, 2388: 1, 2389: 1, 329: 1} (all 3 launches identical: True); largest loop 323 instr; L share of kernel stall samples [77.8, 77.4, 77.2] %, of warp-instr [84.9, 84.9, 84.9] %
- L stall samples by class (3 launches): WEIGHT_WAIT [18.8, 19.2, 19.0]  TENSOR [17.6, 17.8, 17.9]  SMEM [1.5, 1.4, 1.5]  ALU_ISSUE [62.1, 61.6, 61.7]  (means 19.0 / 17.8 / 1.5 / 61.8)

## bs256  (M1_TIME median 204.13 us)
- loops: 18 stage loops, sizes {323: 7, 2388: 1, 2389: 1, 326: 8, 329: 1} (all 3 launches identical: True); largest loop 323 instr; L share of kernel stall samples [81.6, 81.6, 81.6] %, of warp-instr [85.8, 85.8, 85.8] %
- L stall samples by class (3 launches): WEIGHT_WAIT [16.2, 15.5, 16.1]  TENSOR [19.2, 19.3, 19.1]  SMEM [1.5, 1.6, 1.6]  ALU_ISSUE [63.0, 63.6, 63.3]  (means 15.9 / 19.2 / 1.6 / 63.3)

## Rules
1. Static check (15.4 vector ops/word, 324-instr loop): found vector ops/word 15.38 and 15.38; largest loop 323 instr (README says 324; a difference of 1 instr) -> **PASS** on ops/word (it is the HMUL2/LOP3/PRMT/SHF/IMAD consumer loop: 16 HGMMA per iteration present => a tensor-core loop WAS found, not 'NO tensor-core loop found').
2. bs256 ALU share >= 50 % AND L >= 50 % of the kernel's stall samples: ALU_ISSUE mean 63.3 % (min 63.0), L share 81.6 % -> **CONDITION MET**.
   pooled dynamic mix of L at bs256 (mean of 3 launches, % of warp-instr executed): LOP3 23.8, HMUL2 18.9, IMAD 16.5, SHF 9.9, uniform(U*) 8.2, PRMT 4.7, HGMMA/HMMA 4.7, WARPGROUP 4.7, other 2.5, LDS/LDSM 2.4, BRA/branch 1.6, SYNCS(mbar) 1.3, LEA/IADD3/VIADD 0.8
   README ceiling formula (non-core share of L's executed instr) x ALU share x L share x kernel time, evaluated as written (a FORMULA READOUT of a pre-registered upper-bound estimate, CLAIMED-type, not a measured saving):
   - variant 1, non-core = LEA/IADD3/VIADD + uniform + branch + other = 13.1 %: 0.131 x 0.633 x 0.816 x 204.13 us = 13.8 us
   - variant 2, + WARPGROUP + SYNCS(mbar) counted as non-core = 19.1 %: 0.191 x 0.633 x 0.816 x 204.13 us = 20.1 us
   (the README names the non-core set loosely; the two variants bracket it)
3. bs256 WEIGHT_WAIT + TENSOR >= 50 % of L: 15.9 + 19.2 = 35.1 % -> **CONDITION NOT MET**.
4. bs32 WEIGHT_WAIT >= 40 %: 19.0 % -> **CONDITION NOT MET**.
5. bs32 vs bs256 class differences (points): WEIGHT_WAIT 3.1, TENSOR 1.4, SMEM 0.1, ALU_ISSUE 1.5 -> all < 5 points: **not findings** per the rule. Per-launch blocks agree (spread within a bs <= 0.7 points).
6. Clock: `sm__cycles_elapsed.avg.per_second` was NOT exported (bs*.raw.txt holds gpu__time_duration, grid, registers, smem, sm__cycles_active.avg only) -> rule 6 cannot be evaluated as written. Indirect: sm__cycles_active.avg / gpu__time_duration = lower bound of the SM clock:
   - bs32: [1.664, 1.661, 1.612] GHz (>= 1.61; nvidia-smi during the ncu pass: constant 1830 MHz in clk_bs32.csv, no slowdown bit: reasons only 0x0 / 0x1 idle). Not proof that ncu ran at 1830; stall shares are used as shares only.
   - bs256: [1.664, 1.676, 1.652] GHz (>= 1.61; nvidia-smi during the ncu pass: constant 1830 MHz in clk_bs256.csv, no slowdown bit: reasons only 0x0 / 0x1 idle). Not proof that ncu ran at 1830; stall shares are used as shares only.
