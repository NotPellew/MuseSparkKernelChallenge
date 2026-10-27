# Agent Context Snapshot: Prefill Optimization Lane (`prefill_round`)

Context snapshot for the prefill layer optimization lane (`muse_prefill_layer`) across Rounds 8 through 11, culminating in the 1.4986× board row and the Round 11 dequant-box A/B experiment.

---

## 1. Goal
Maximize geometric mean speedup on `muse_prefill_layer` across all 8 evaluation shapes (first-turn, turn-1, and turn-4 prefill sequences from $T=753$ up to $T=16,384$) on NVIDIA H200 SXM, optimizing long-sequence grouped GEMMs, MoE expert token dispatch, and attention boundary fusions.

---

## 2. What Was Done
- **Rounds 8–9**:
  - Implemented pre-gathered grouped GEMM dispatch for $T=753$ and $T=16,384$.
  - Shipped `cand_r8_f2.py` (1.3933×) and `cand_r9_f2.py` (1.4102×, check `921000ff885942a4`). [audit 10-27: was "cand_r9_f2.py 1.43×"; source job 921000ff885942a4 / `problems/prefill_layer/NOTES.md:755-772`]
- **Round 10 Stage A & B**:
  - Investigated block-barrier latency in `ckw` MoE kernels (`cand_r10_lab4.py`, check `726958798bee436b` = 1.4791×).
  - Adopted the `KPS2` variant pair (#2/#3: 201 regs / 0 spills / 169 KB smem), removing one block synchronization barrier per stage for $T=753$ and increasing threshold to 512 routes for $T=3012$.
  - Delivered `cand_r10_f5.py` (MD5 `a69669d4383494feddc27fce6fa79bed`), which passed exact check `b3a3a19af0664650` (1.4946×) and achieved **1.4986×** on official scored run `eb5ae001cc3149f1` (swapping the board row).
- **Round 11 (Dequant Box A/B Experiment)**:
  - Formulated and tested Backlog Item P1 (`cand_r11_lab1.py`, check `a8a0cda8836b4c9a` = 1.5234×, timed path = f5).
  - Paired MoE-alone test compared fused W4A16 engines against the dequant box + quack BF16 grouped GEMM at $T=3012$ and $T=16,384$.
  - Proved all fused W4A16 engines lost (1.11×–1.69× slower). Confirmed dequant box stays.

---

## 3. Decisions & Why
- **Adopted KPS2 MoE Variants in `f5`**: Probes confirmed MoE execution at $T=753$ was latency- and barrier-bound (loads and barriers took ~50% of runtime). KPS2 merged two $k=64$ passes per stage into one barrier, improving turn-1 sliding by 3.8% and turn-4 sliding by 2.8% (`problems/prefill_layer/NOTES.md:12-20`).
- **Retained the Dequant Box (Rejected Fused W4A16 P1)**: The hypothesis that fused W4A16 grouped GEMMs would eliminate the 221 µs + 111 µs dequantization launches was refuted; fused kernels could not match the tensor core execution efficiency of clean BF16 tiles, and persistent grid-spinning engines deadlocked with concurrent side-stream GEMMs (`problems/prefill_layer/NOTES.md:1-5`).
- **Rejected Softmax Vectorization without Running Max (P2)**: Prevented catastrophic check failure after proving max logit bound of 43.8 overflows FP16 max ($e^{43.8} > 65504$) (`dev/research/ideas/VERIFY_prefill_2026-10-27.md:59-66`). [audit 10-27: was "nonexistent dev/research/VERIFY_prefill path"; source `dev/research/ideas/VERIFY_prefill_2026-10-27.md:59-66`]

---

## 4. Dead Ends
- **Fused W4A16 grouped GEMMs at prefill sequence lengths**:
  - `ckw (0,1)`: 1.12×–1.18× slower.
  - `ckw (2,3)`: 1.11×–1.15× slower.
  - `r20 Fh`: 1.50×–1.69× slower.
- **TMA on ckw MoE kernels (`ckw2`)**: Measured slower than `cp.async` double-buffered rings on prefill chunk geometry.
- **Unscaled / No-Max FP16 Softmax**: Caused immediate NaN overflow on test distributions.

---

## 5. Final Numbers & Evidence
- **Board Submission**: Scored run `eb5ae001cc3149f1` = **1.4986×** speedup (`score_us`: 258511.72 µs, CI [1.476, 1.521], rank 184).
- **Exact Check (`b3a3a19af0664650`)**: Passed 5/5 tests. Speedup **1.4946×** [1.4722, 1.5170] (`score_us`: 259201.95 µs).
  - Per shape speedups: `t1 s` 1.458×, `t1 f` 1.295×, `t4 s` 1.551×, `t4 f` 1.332×.
- **Lab Check 4 (`726958798bee436b`)**: Passed 5/5. Speedup 1.4791×.
- **Lab Check 11 (`a8a0cda8836b4c9a`)**: Passed 5/5. Speedup 1.5234× (timed path = f5; the delta versus the f5 board run is consistent with judge noise, not a kernel improvement). [audit 10-27: was "delta is judge node noise"; source job a8a0cda8836b4c9a / `problems/prefill_layer/NOTES.md:1`]
- **Review Status**: Pre-submit review completed **CLEAN** by DeepSeek (`dev/research/deepseek_presubmit_prefill_f5.md`) and GLM-5.3 Flash (`dev/research/glm_presubmit_prefill_f5.md`). 160/160 poisoned replays passed on local twin.

---

## 6. Decisive Handoff Passages (Verbatim)

From `problems/prefill_layer/NOTES.md:1-5`:
> "**ROUND 11 (Oct 27): dequant-box A/B, nothing adopted.** `r11/cand_r11_lab1.py` (md5 3c26abbf8d6ad0eff389e6614799d919; timed path = f5, so the check score is f5's table). Check a8a0cda8836b4c9a = 1.523× [1.501, 1.546], passed, prepare 163.6 s (LAB start 117 s, Fh build 45.2 s, LAB 46 s, total 164 s). Local sm_120 gate PASSED (S=3 KPS=1 twin, 81 regs, 0 spill, 41 KB): T=40 all/replay/mix 4.72e-3/4.72e-3/4.34e-3, T=300 4.90e-3/4.90e-3/4.64e-3. H200 MoE-alone, 5 reps, paired vs the f5 board hybrid. Adopt only if every seeded ratio ≤ 0.97 and every reference error < 2e-2. Fh is serial (cold ck/ckw, then Fh): its DFL spins inside the grid and a side-stream cold GEMM can deadlock it. Seed 1 does not run the reference (err printed nan); seed 0 is the numeric gate. All six decisions are keep. No frozen file. Not submitted. Do not edit `r11/cand_r11_lab1.py` or `r11/t_fh.py`.
> - T=3012#0 board 1098.0 µs err 4.92e-3 | ckw01 1292.6 r=1.1772 | ckw23 1263.5 r=1.1507 | fh 1740.8 r=1.5854 (err 4.76e-3). Hot 3, thr 512.
> - T=3012#1 board 1147.0 | ckw01 r=1.1466 | ckw23 r=1.1192 | fh r=1.5006. Hot 3, thr 512.
> - T=16384#2 board 3782.2 µs err 4.98e-3 | ckw01 r=1.1342 | ckw23 r=1.1373 | fh r=1.6936 (err 4.76e-3). Hot 15, thr 128.
> - T=16384#3 board 3319.4 | ckw01 r=1.1221 | ckw23 r=1.1086 | fh r=1.6510. Hot 13, thr 128.
> - Fh self-test T=96 err 4.714e-3, replay 4.714e-3. H200 Fh smem 214176, opt-in 232448, occ 1, regs 73, key (4, 1, 4, 4, 32, 1, 0, 2, 1, 0), grid 132. Hiding all cold time still does not reach 0.97. The +5.7% dequant-delete estimate assumed the fused GEMM held today's quack rate; at these T it does not. Leave the dequant box."

---

## 7. Open Next Steps & Resume Protocol
1. **P5: t1-full QKV Split-K Optimization**: Evaluate cuBLASLt split-K descriptors on $T=753$ full attention to bridge the 77 µs vs 29 µs uncompressed gap.
2. **P4: Grouped GEMM NCU Probe on H200**: Schedule 10-minute slot during H200 session to explain the in-situ 492 TFLOP/s vs lab 755–781 TFLOP/s gap.
3. **P2 (Boundary Epilogue)**: Microbenchmark fusing residual reduction into RMSNorm at $T=16384$.
