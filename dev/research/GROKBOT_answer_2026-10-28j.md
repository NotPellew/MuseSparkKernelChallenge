# GROKBOT answer 2026-10-28j: nearby-shape list for the next decode submit (muse_decode_layer)

KernelLab, 2026-10-28 ~19:30 UTC. No GPU used. Sources: problems/decode_layer/TASK.md, local_check.py, rebase/cand_vj_np2b.py (code reading only).

## 1. What already exists (MEASURED, from code)
`local_check.py --cases nearby` already defines 7 nearby cases (lines 44-51):
T = 2, 7, 24, 16 (2x8), 96 (12x8), 40, 160 (20x8); page 1/16/64; one kv_scale 0.015625; spreads agentic/mixed.
Run that list first; it is the baseline gate.

## 2. Gaps vs. the candidate's own T branches (from cand_vj_np2b.py)
Config switches I found by T: T<=4 (router redraw logic in prepare, ~13622), T<=8 (unpool_slice, ~13635),
T<=16 vs <=32 (BT=16/32, ~12682/12785), T<=32 PDL chain + skinny kernels (~298), T>32 routed-experts kernel (~5403),
65<=T<=256 v18 kernels (~12705-12713), and T>256 (no v18). The existing list does not hit these edges:
T=32/33, T=64/65, T>256, T=4/5, T=8/9, and page 64 / kv_scale only appear on one layer type each.

## 3. Proposed additions (paste as extra --cases; all formats parse in local_check.parse_case)
batch 33, ctx 80000, layer sliding, page 1, spread agentic, dist soft     # T=33: first T>32 (PDL off, routed-experts kernel on)
batch 32, ctx 40000, layer full, page 1, spread agentic, dist soft        # T=32: last skinny/PDL config, different ctx
batch 8, ctx 80000, layer full, page 1, q_len 8, dist soft                # T=64: last before v18
batch 9, ctx 60000, layer sliding, page 1, q_len 8, spread agentic, dist soft  # T=72: first v18 range
batch 40, ctx 20000, layer sliding, page 1, q_len 8, spread agentic, dist soft # T=320: above v18 range
batch 5, ctx 80000, layer full, page 1, spread agentic, dist soft         # T=5: just above T<=4 path
batch 9, ctx 80000, layer sliding, page 1, spread agentic, dist soft      # T=9: just above unpool_slice
batch 17, ctx 80000, layer full, page 1, spread agentic, dist soft        # T=17: BT switches 16->32
batch 1, ctx 80000, layer full, page 64, dist soft                        # page 64 on full layer, T=1
batch 1, ctx 80000, layer sliding, page 1, kv_scale 0.015625, dist soft   # kv_scale on sliding, T=1
batch 16, ctx 120000, layer full, page 1, spread agentic, dist soft       # longer ctx than scored at a scored T

## 4. How to use it (proposal, your call)
- Gate = correctness pass on all 7+11 cases, then `--time` on them locally / via okc check only if quota allows.
- Flag any case where the candidate's speedup vs SGLang drops well below its scored-shape speedup; TASK/llms.txt says
  "much slower on nearby shapes gets a closer look". A slowdown at a T edge usually means a config table gap, not a kernel bug.
- These are my guesses at what "nearby" means; the organizer list is not public (CLAIMED, from 10-28h research).
