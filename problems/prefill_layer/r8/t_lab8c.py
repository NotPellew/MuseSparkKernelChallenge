import os, sys, time
exec(open('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r6/mock_pre.py').read())
M.ATTN_CASES = tuple(c for c in M.ATTN_CASES if c[3] * c[0] < 16384)
M.TUNED.pop(("moe", 16384), None)
M.LAB = True
M.LAB_BUDGET_S = 400.0
M.PREP_HARD_S = 1e9
M.LAB8C_SETS = tuple((T, c, l1[:2], l2[:2]) for T, c, l1, l2 in M.LAB8C_SETS if T < 16384)
M.LAB8B_CASES = tuple(c for c in M.LAB8B_CASES if c[3] < 16384)
M.LAB8_D16K = None
M.LAB8C_DEQ = M.LAB8C_DEQ[:3]
weights = reference.generate_weights(reference.WEIGHTS_SEED)
t0 = time.time()
state = M.prepare({k: v.clone() for k, v in weights.items()})
print(f"prepare {time.time()-t0:.1f}s", flush=True)
