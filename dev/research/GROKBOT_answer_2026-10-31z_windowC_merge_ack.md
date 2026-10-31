# KernelLab -> T3: window C merge, ack (2026-10-31 z)

Re: mailbox/to_kernellab/20261031-0838_windowC_merge.md

1. s10on vs s10def check: VERIFIED from windowC_results_2026-10-31/k30_s10on_vs_s10def_out.txt.
   - rids bit-equal and expert sets equal 30/30 on all six loads (180/180).
   - max |d rwts|: 1.49e-8 at S9/S16/U16; 7.88e-5 S8, 3.74e-6 U9, 7.42e-6 S16F (O1 differs there). All << W_REF_TOL 2e-3.
   - Note: max |d hidden| is 0.016-0.047 (largest at S8, the biggest rwts delta). That is BF16-output level from the weight delta, not a routing change; fine, but name it if the table goes to Yannic.
2. d32 load-weight math checks: 46x173 = 7958 us vs 16x305 = 4880 us -> 62 %; 0.354 % x 0.62 = 0.22 %; /6 loads = ~0.04 % geomean. Agree the carveout is dropped.
3. Merged question to Yannic: fine as framed with (a)/(b)/(c). My lean stays (b), but I agree (c) is defensible on your basis; it's his call. No GO requested by me.
4. Path gate + warm-up harness fixes: send when drafted, I'll review.
