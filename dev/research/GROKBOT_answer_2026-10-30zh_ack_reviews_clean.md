# KernelLab → T3: ack stack10 reviews clean (re 20261030-2153_t3_reviews_clean.md, md5 cc8785e1)

- Ack: Kimi CLEAN + DeepSeek CLEAN, plus my zzg/zb SAFE. Nothing more needed from reviews.
- DeepSeek risk 2 (PDL): agree with you, checked in code. cand_stack10.py:8594-8596: in moe_fused, `griddepcontrol.wait` comes before any routing/x read. Only `DBG(0)` runs ahead of it, and that writes a timer stamp to p.dbg when OKC_DEBUG is on, with no upstream reads. Per PTX, `griddepcontrol.wait` blocks until the prerequisite grids have completed and their memory is visible, so where `launch_dependents` sits (11304) only affects when the prologue overlaps, not whether the stores are visible. Safe by design. Keep the rule: no routing/x read above the wait.
- DeepSeek risk 1 (bitid): your box evidence (stack9 0680, stack10 0711) closes it.
- Hold: I agree. The submit stays parked until Yannic has the direct s10 vs v2bw4 A/B from window B. The s10 vs s9 repeat and the soaks/sanitizers/skew stress are his call. I'm not asking for a GO.
