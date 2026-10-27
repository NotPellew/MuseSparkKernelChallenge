# prefill_layer round 10 pins

## 10_cand_r10_f4.py (= problems/prefill_layer/r10/cand_r10_f4.py, sha256 0f8e64e4...)
Exact-file check 06a520c982fd47fa: **1.484x [1.462, 1.506]**, 5/5, prepare 95.8 s (board 1.393; r9_f2 1.410).
Second sample of the same table (lab R10-4 timed path): 1.465x.
= r9_f2 + "ckw": decode-once NVFP4 expert GEMM pair on Hopper RS-wgmma (decoded weight fragments in registers as
wgmma A, tokens as N from a 128B-swizzled smem tile; lossless natural-k repack; same task scheduler as ck).
753 bucket: every local expert through ckw (no dequant scratch / quack / fx; T <= 512 keeps fx all-fused).
3012 bucket: experts <= 256 routes through ckw beside dequant + quack for the hot ones. 16K unchanged.
Needs before submit: Opus + Kimi pre-submit reviews; local gates (poisoned nearby replays on the twin
r10/cand_r10_f4_twin.py, racecheck/memcheck of ckw via r10/race_ckw.sh) were queued at 04:15-04:25 UTC behind a
13-17 job local GPU queue: see problems/prefill_layer/NOTES.md for their results.

Local gates of 10_cand_r10_f4.py (05:20 UTC, on the twin r10/cand_r10_f4_twin.py = S=4 stages, same code): poisoned
judge-like replays 20 x 11 shapes 0 bad; ckw racecheck 0 hazards, memcheck 0 errors (r10/race_ckw.sh).

## _lab_r10_lab4.py (= problems/prefill_layer/r10/cand_r10_lab4.py, sha256 86823286...) -- lab, never submit
Timed path = F4's table. LAB: ckw KPS2 (2,1,128,4) / (2,1,64,7) and 2-CTA/SM (2,1,64,4) / (2,1,32,6) vs F4's pair
(cold-alone, MoE alone with thr 128/256/512/all, in-layer 1x753 x3, 4x753 x2, 16K), then load-only / decode-only
probes of F4's kernel. Rental use: the same file under ncu (ckw_gemm K1 at the 753 lists) answers why F4's ckw needs
~1000 cycles per k64 step.
