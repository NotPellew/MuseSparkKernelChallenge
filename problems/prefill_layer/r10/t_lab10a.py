import os, sys, time
exec(open('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r6/mock_pre.py').read())
M.ATTN_CASES = tuple(c for c in M.ATTN_CASES if c[3] * c[0] < 16384)
M.TUNED.pop(("moe", 16384), None)
M.TUNED.pop(("ck", 16384), None)
M.LAB10_LAYER = tuple(c for c in M.LAB10_LAYER if c[2] < 16384)
M.LAB10_LISTS = M.LAB10_LISTS[:2]
M.CK_SMEM_LOCAL = 99 * 1024
M.CKW_SMEM_LOCAL = 99 * 1024
M.CK_VARIANTS = [(8, 2, 16, 4, 1, 0, 1, 1), (8, 2, 16, 4, 0, 0, 1, 1)]
M.LAB = True
M.LAB_BUDGET_S = 600.0
M.PREP_HARD_S = 1e9
M.LAB10_REPS = 2
weights = reference.generate_weights(reference.WEIGHTS_SEED)
t0 = time.time()
state = M.prepare({k: v.clone() for k, v in weights.items()})
print(f"prepare {time.time()-t0:.1f}s", flush=True)
