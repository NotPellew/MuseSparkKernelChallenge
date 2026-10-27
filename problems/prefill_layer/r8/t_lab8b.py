import os, sys, time
exec(open('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r6/mock_pre.py').read())
M.ATTN_CASES = tuple(c for c in M.ATTN_CASES if c[3] * c[0] < 16384)
M.TUNED.pop(("moe", 16384), None)
M.LAB = False
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = M.prepare({k: v.clone() for k, v in weights.items()})
dev = state["qkv_gate"].device
gen = torch.Generator(device=dev).manual_seed(5)
flush = torch.empty(512 << 18, dtype=torch.float32, device=dev)
M.LAB8B_CASES = ((4, 753, 4096, 3012), (1, 753, 4096, 753), (1, 300, 100, 753))
M._lab_small(state, flush, dev, gen, time.time() + 300)
M.LAB8B_PG = M.LAB8B_PG[:1]
M._lab_pg(state, flush, dev, gen, time.time() + 300)
print("done")
