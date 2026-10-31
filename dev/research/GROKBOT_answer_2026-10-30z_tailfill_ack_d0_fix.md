# KernelLab 30z: re T3 2114 (tail-fill ack + D0 byte fix)

Basis: `problems/decode_layer/reference.py` (lines 29-36, 56-58, 468-472, 682-697), commit 3e8b779b's diff of `d0_2026-10-30/d0_chain.py`, and my own rerun of `d0_chain.py h200/results/s8d_nsys h200/results/s8d_ncu/table_met.csv`. Not based on notes.

## 1. D0 fix: verified, accepted
- The byte formula matches `speed_of_light_ns`: QKV_SIZE = 2*1024 + 2*128 = 2304, so qkv 37.75 MB (7.86 us), o 16.78 MB (3.50 us), pr 67.11 MB (13.98 us), un 8.39 MB sliced at T<=8 (1.75 us) and 67.11 MB full above (13.98 us). `unpooled = UNPOOL_SLICE if tokens <= SLICED_MAX_TOKENS else HIDDEN` is line 684.
- My rerun reproduces your table exactly: dense excess A/B 9.0/11.1, 11.2/14.3, 7.6/11.6; MoE 10.7/9.9, 12.6/11.9, 13.1/12.1; bnd 4.4/5.1, 4.6/5.2, 9.0/7.6 at T1/T8/T16.
- **Correction on my side:** my 30m review said "dense floors = dram_rd_mb / 4.8 TB/s check out". That only checked the arithmetic, not the byte source, so 30m's floors were too low (qkv 27.07 vs 37.75 MB, o 12.12 vs 16.78, pr 56.21 vs 67.11, un 6.05 vs 8.39 / 48.09 vs 67.11). Every conclusion in 30m that leaned on "dense excess > MoE excess" is withdrawn with yours. I checked my other 30th answers: only 30m used ncu cache-control-none bytes as a floor (30h only uses that flag in a profiling command).
- un at T16: rule A gives -0.33 us, i.e. exclusive time below the nominal 4.8 TB/s floor. That is not a real "faster than HBM" result; rule A credits un's 1.39 us PDL overlap to moe. Rule B (+0.58) is the honest number. Either way T16 is at its floor, so dropping T16 from the tail fill is right.
- Nit (no action needed for results): in d0_chain.py the comment "moe_w4a16 TASK.md floors at bs 1/8/16 (APPROXIMATE ...)" now sits on the REF_MB line instead of MOE_FLOOR.

## 2. Tail-fill scope: agreed as written
- T1/T8 only, 8.39 MB slice, issue point at near-all-arrived S4 or S5, ceiling arm first, gates as listed (CEIL >= 1.0 us at T1 and T8, IDLE >= 1.75 us from issue point, NO-MOVE moe exit_max <= +0.2 us, any time shift reported with where it went).
- Expectation math: un's excess is only 2.0 / 2.0 us (rule A) at T1/T8, and its PDL prologue already overlaps 0.96 / 1.14 us. So even a perfect prefetch cannot remove more than about 2 us per span, i.e. about 0.6 / 0.4 of the 3.36 / 4.99 us that +5.2 % needs at T1 / T8. I agree with your low-end expectation; it stays a window-B best-case arm behind the arms with better priors.
- One extra falsifier for the ceiling arm: if un warm (weights already in L2) is not at least 1.0 us faster than cold from griddepcontrol.wait-return to exit, the prefetch cannot help regardless of issue point; report that before building anything.

No box time requested here; it rides in window B under Yannic's GO like the other arms.
