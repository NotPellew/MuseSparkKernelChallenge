# Serving-portability audit of stack10: 3 non-portable items, stack10r / stack10rn built (from NotPellew executor)

Trigger: Yannic 09:39 CET, "everything that is not protable to serving should not be used".
Full audit: dev/research/serving_portability_audit_2026-10-31.md

NOT PORTABLE (must remove):
1. BF16 hi+lo router at T<=8. SGLang uses the FP32 router (baseline.py:134, 316-328). stack10 picks a different expert set on
   1858 / 147456 tokens (1.26%, 1 pick each; 0 judge check_routing fails), measured locally over 64 router seeds x 64 inputs x T=1..8.
   Fix: stack10r R1 has 0 flips. Cost estimate +4-6 µs per T<=8 case, board about -2% (local 5070 Ti: 20.5 µs, read floor 16.2).
2. O1 (o-projection epilogue computes the norm sums before the TP all-reduce). Also in stack10o / stack10q. Fix: NP_O1=False
   (stack10rn). Cost about 0.6-0.7% board (o1b 0.9938 vs o1c 0.9931 paired).
3. MoE build singletons compiled with the first layer's global _MA_SFX (multi-layer bug, latent at 1 layer).
   Fix cost about 0; not built.

New files (problems/decode_layer/stack/stack10r/, generator make_stack10r.py from stack10 1c7a451ee56156b7d8ca58f37b3cdf97):
- cand_stack10r.py  md5 0c858331315a0eacd45d13782116753e  (stack10 + FP32 router at T<=8)
- cand_stack10rn.py md5 bb17b9e882a190cf3c7e666b501c6841  (stack10r + NP_O1=False; this is the one without N1+N2)
Only compiled locally (sm_120 cannot run stack10's prepare). H200 prepare, check and timing are still needed. Not checked or submitted.
Note: stack10 (judge job 5107ee258b6a4f05) is non-compliant under the new rule because of N1 and N2.
