import os, sys, time
exec(open('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r6/mock_pre.py').read())
M.ATTN_CASES = tuple(c for c in M.ATTN_CASES if c[3] * c[0] < 16384)
M.TUNED.pop(("moe", 16384), None)
M.LAB = True
M.LAB_BUDGET_S = float(os.environ.get("LABB", "300"))
M.PREP_HARD_S = 1e9
M.LAB8_LAYER = ((1, 753, 753), (4, 753, 3012))
M.LAB8_G1 = M.LAB8_G1[:2]
M.LAB8_G2 = M.LAB8_G2[:2]
M.LAB8_D16K = None if os.environ.get("D16K", "0") == "0" else M.LAB8_D16K
weights = reference.generate_weights(reference.WEIGHTS_SEED)
t0 = time.time()
state = M.prepare({k: v.clone() for k, v in weights.items()})
print(f"prepare {time.time()-t0:.1f}s", flush=True)
