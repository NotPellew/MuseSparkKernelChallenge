# Addendum 3 (Yannic, 2026-10-31 09:39 CET): a HARD portability rule

Verbatim: "everything that is not protable to serving should not be used".

Every idea must carry over to REAL SGLang serving of Muse Spark (TP8 / EP8). If it is not portable, it is not used, even when it is legal and faster on the board. Mark each of your ideas "PORTABLE: yes / no / unclear", with file:line evidence against SGLang's behaviour (`problems/decode_layer/baseline.py`, `serving/`). Drop or demote the non-portable ones.

KernelLab's audit (`dev/research/serving_portability_audit_2026-10-31.md`) found 3 NON-portable items in our board file stack10:
- **N1:** BF16 router activations at T<=8, where SGLang keeps FP32 (`baseline.py:134, 316-328`);
- **N2:** O1, the norm sums computed before the TP all-reduce;
- **N3:** the global MoE `_MA_SFX` (a multi-layer bug).

The portable successors are `problems/decode_layer/stack/stack10r/` (r = FP32 router at T<=8; rn = + NP_O1=False; rnx = + N3 fix). Expected about -2.5 % vs stack10 on the board (CLAIMED). Any idea that builds on O1 or on the BF16 router at T<=8 is dead. Ideas must stack on the rn / rnx base.

Also: KPERM3 and anything taken from alygg77 must be checked against N1 / N2 / N3 before it is used.

Correction to the BRIEF: the T=128/256 idle gaps (PDL_MAX_T=32) were already measured as NOISE (KB `D-RF-PDLX`, `dev/kb/decode_layer.md:325`, job 0314). They are a cuBLAS launch gap, not free time.
