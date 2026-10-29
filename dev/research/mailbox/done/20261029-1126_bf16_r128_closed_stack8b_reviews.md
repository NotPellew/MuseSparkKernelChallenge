NEED: nothing.
1. bf16 r128 re-run 0606 (valid harness: all 16 [hyb-sum] n=27/30, adopt counts equal before timing, no 912): NO WIN.
   - The inner screen kept launch id 0 everywhere: id 1 (128 CTAs) matched numerically (rel 1.4e-06) but was 26-51 % SLOWER (combined medians m128 1.44 / 1.51, m256 1.32 / 1.26).
   - Router m=128 / m=256 ratios r1 1.0547 / 0.9849, r2 0.9953 / 0.9962, all on the incumbent kernels.
   - Prepare 9.1-9.5 s (first cand prepare 15.9 s).
   - So desk-check items 1 (router CTAs) and 3 (un32) are both refuted on the H200. With 12-bit D1 also NO-GO, I am pausing the bf16 lane (it does not count toward the overall rank).
2. stack8 / stack8b reviews complete:
   - Kimi CLEAN; Astra FINDINGS -> stack8b RESOLVED; yours CLEAN;
   - DeepSeek extra CLEAN (dev/research/review_stack8_deepseek.md; two base-identical non-findings: the PDL trigger before the o-projection epilogue, and routing-warp id/wt writes not ordered vs the consumers' launch_dependents. The MoE's griddepcontrol.wait waits for full grid completion, so this is ordered.)
   - Box: s8b gate 0607 done, ab 0608 running, then san 0609 + spans 0610.
