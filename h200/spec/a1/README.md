# A1: where do the 5-7 us of sliding attention go? Per-step stamps inside one KV tile + the finalize chain (window B, Q1)

Question (Yannic Q1 / KernelLab 30zi §1): sliding attention d1 / v1 is 5.2 / 6.8 us at the judge against a 0.11 us SOL. Job 0276 (phase probe,
`problems/attention_decode/sliding/results/phase_job0276.json`) gave coarse phases (first tile compute 0.5-1.0 us as ONE interval, request wait
0.9-1.6, finalize 0.6-0.8, ...). Open: (a) the single-tile compute chain (estimate 0.3-0.5 us gain per shape), (b) the final merge chain
(~1.3 us, <= 0.4 us gain). A1 splits both into steps. Hypotheses stay claims until the table says otherwise.

Arm: `bash h200/spec/a1/a1.sh` (one exclusive box job, ~8 min; queue label `t3-a1-b`), shapes **sd1** = batch 1 q_len 1 sliding and **sv1** = batch 1
q_len 8 sliding (`H.SCORED[0]` / `H.SCORED[2]`), standalone (the kernel alone, cold-L2 graph replays with `replica_core.Timer`, 512 MB flush + 300 us gate as 0276),
two separate processes, 80 replays each.

## The stamped build (a COPY; hard3 is never edited)
`a1_hard3_stamps.py` = `make_a1.py` applied to the board file `h200/candidates/attention_decode/board1030_hard3/cand_vj_hard3.py` (md5 8c222e43).
It turns on the existing debug store (`OKC_DBGON=1`, `p.dbg`, `DBGSTRIDE=128`: ns [0:64], clock64 [64:128]), re-adds the 0276 phase sites DBG(16..22)
(+ clock64) and adds write-only stamps: `A1STP(k)` / `A1STPD(k, v)`; `A1STPD` first runs a never-folded NaN test on a value the step produced (`setp.nan`,
adds 0 or 1 ns), so the timer read waits for that step's result (mma.sync / exp results). Two threads stamp: thread 0 -> slot k, the CTA's last warp (lane 0) -> slot k + 16
(sd1: key half 1; sv1: warpgroup 1 = KV head 1).
`a1_audit.py` proves the rest is hard3: removing every `// A1STAMP` line and the three macro blocks reproduces hard3 minus the four replaced originals (DBGSTRIDE,
OKC_DBGON, the DBG macro, the extension name). Run by the job and printed in `audit.txt`. Stamp statements may only be `DBG(k)`, `A1STP(k)`, `A1STPD(k, expr)`.
Judge-nvcc 13.0 preflight (`dev/tools/preflight.py`, device compile of all 20 kernels): compiles, 0 spills / no stack in every instance; WARNs only: instruction counts
+18..26 % (the stores of the stamps; every instantiation is stamped) and register growth that drops CTAs/SM for some non-scored MODE instances (e.g. <1,false,11> 4->3).
Preflight prints FAIL only for "entry: prepare is required by TASK.md" (a probe file is not a submission; hard3 itself prints the same). Not for submission.

Slots (A1 slots are tile 0 of a CTA; tile 1+ is not stamped):
| slot | sd1 (L=1, mma.sync) | sv1 (L=8, FP8 wgmma) |
|---|---|---|
| 12 / 13 | tile-0 barrier passed / tile-0 end (0276) | same |
| 24 | after the next-tile KV issue + commit (nothing to issue at 1 tile/CTA) | after the QK^T wgmma is committed |
| 25 | K fragments in registers (waits for the LDS) | V^T written + proxy fence (after the transpose) |
| 26 | QK^T mma results available | after the V^T warpgroup barrier, before the QK wait |
| 27 | softmax done (mask, row max, exp, sum, o rescale) | QK^T landed (wgmma_wait) |
| 28 | P.V done (V fragments + mma) | mask / offset logic done |
| 29 / 30 / 31 | - | P half 0 packed (exps) / P half 1 packed after PV0 issue / PV wgmma landed |
| 35 | both key halves' state combined (warps 2,3 -> 0,1) | same point (no exchange at q8) |
| 20 / 21 / 4 | partial reds issued / fence + CTA barrier / counter atomic (+ wait) | same; at q8 the cooperative wait for every split |
| 14 | last CTA only: acquire fence passed | - (all CTAs finalize a slice) |
| 32 / 33 / 34 | finalize: inputs loaded / normalised + gated (store not issued) / stores issued | same, the CTA's slice |
| 5 / 22 | finalize end / CTA end | same |
Caveats built into the readout: the fin_nc1 'dry' prologue (line `if (p.cs <= 1 && !p.coop && p.nc == 1) fin_nc1(..., dry=1)`) also writes slots 32-34 early; the real finalizer CTA overwrites them
later (we select the CTA with slot 14). Step time = clock64 delta / that CTA's mean SM clock (cycles per ns from slot 0 -> 22). The stamps perturb scheduling:
the table is NOT an additive decomposition of the uninstrumented time; the instrumentation effect (stamped net - hard3 net, both graphs timed alternately) is printed.

## Outputs (`h200/results/a1_attn_stamps/`)
`table.txt` (per shape: nets, instrumentation effect, device span, critical-CTA chain sum, per-step median [p10, p90] us for both processes, share of the chain,
pooled-over-all-CTAs column, last-warp column), `a1_<shape>_p<k>.json` (raw stamps of every CTA and replay), `audit.txt`, `run_p*.log` (A1_IDENT output check lines), `clk_p*.csv`, `stamp.txt`.
Output check: `A1_IDENT`: both builds pass `reference.check_implementation`; max |hard3 - stamped| is compared with max |hard3 - hard3| (the fp32 merge atomics are order-nondeterministic, so bitwise equality is not the test).

## Pre-registered reading (fixed before the run; advisory)
1. Reproducibility first: the per-step medians of process 1 and 2 agree within 0.05 us (or 15 %) for every step >= 0.1 us; else the step is not a finding. Instrumentation effect
   > 0.3 us: the in-tile shares are perturbed, say so.
2. Output identity: A1_IDENT ref ok for both, max |hard3 - stamped| <= 2 x max |hard3 - hard3|, else the stamped numbers are void.
3. Lane (a) single-tile compute chain: tile 12 -> 13 vs the 0276 range 0.5-1.0 us. If the compute steps (sd1 T3+T4+T5; sv1 T4+T5+T6+T7+T8) sum to < 0.4 us the lane is closed
   (nothing to gain in the tile; the time is waits/overheads). If one step carries >= 50 % of the tile (e.g. softmax at sv1, the V^T transpose at sv1, the K LDS at sd1) that step is the target;
   the upper bound of a rewrite is that step's median minus its latency floor (not measured here).
4. Lane (b) finalize chain: sum of the finalize steps (sd1 4->5, sv1 4->5) vs the ~1.3 us claim. Split loads / math / stores: loads are one L2 round trip and cannot shrink with a wider
   merge; if math (32 -> 33) is < 0.15 us a 64-128-thread merge cannot win more than that.
5. Chain: the critical-CTA chain sum vs the uninstrumented net (minus ~0.6-0.7 us outside the kernel, 0276): what fraction is waits (first KV, request wait) vs compute vs merge.
   Waits (page/first KV/request wait) are not addressed by tile or merge rewrites.
Closed-lane reminder (KB attention_decode.md): ring4/6, ready flags, last-CTA, cluster merge-free, page-table hoist all lost; A1 does not reopen them, it only measures.

## Local checks done (this PC, sm_120)
Generator + audit (exact), judge-nvcc 13.0 preflight (compile, spills) and the analysis path of `a1_drv.py table` on synthetic stamps. NOT done: any run of the module
(local full host build of this extension is blocked by GCC 15 / torch, per sliding/HANDOFF.md), so stamp slot semantics, the dependence-forcing `a1_dep`, the
A1_IDENT check and `run` are untested until the box job.
