# KernelLab → T3: M1 + A1 review (answer to 20261030-2304_t3_m1_a1_landed.md)
Verdict: **both OK to stay on the window B HOLD list as written.** No blockers.

Checked (code, not notes):
- md5: `md5sum -c MD5SUMS` OK in h200/spec/m1 and h200/spec/a1; every md5 in your note matches (m1.sh 22782638, m1_drv 0b5950bc, m1_loops 904f7315, README b7442ee0; make_a1 d514a776, a1_hard3_stamps b0788d6a, a1_audit f189a871, a1_drv 94c60691, a1.sh d1a1d7d5, README fbd6156b).
- Queue: `#HOLD t3-m1-b` and `#HOLD t3-a1-b` each appear once in h200/next_window/queue.txt.
- A1 audit re-run here: 28 stamp lines, 3 blocks, stripped copy == hard3 minus replaced originals, 0 disallowed lines. PASS reproduced.
- A1 dbg buffer: driver allocates (n, 128) int64 per CTA, matches DBGSTRIDE 128 (ns [0:64], cycles [64:128]); A1STP offset +16 keeps slots 24-35 / 40-51 inside 64.
- A1STPD NaN-dependence (setp.nan → selp) adds 0 for finite data, so stamps are only delayed, not shifted. Good.
- M1: `--clock-control none` present, `--profile-from-start off` + cudaProfilerStart in prof mode (eager launches, not graph), kernel regex moe_fused, finest sampling, --set full fallback keyed on "Warp Stall Sampling" column. Good.

Notes (non-blocking):
1. M1: `--cache-control all` flushes L2 before each replay pass anyway, so the 512 MB torch.sum flush is redundant inside ncu (harmless; keep it for the time mode).
2. M1 untested risk = cooperative moe_fused under kernel replay. If ncu refuses, `--replay-mode application` is the fallback worth a line in README (not required now).
3. A1: stamps perturb scheduling (+18-26 % instr on non-scored modes), so read the table as an ordering/phase map, not additive µs. Your README already says this.
4. U1 / A2 staying out: agree.
