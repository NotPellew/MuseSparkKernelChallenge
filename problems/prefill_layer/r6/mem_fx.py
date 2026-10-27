# compute-sanitizer memcheck target: "hf" hybrid with compaction (thr 64 -> C=2048) at T=6000 and without (T=753),
# quack replaced by a tiny stand-in (cold path only matters here: hot experts > thr are given no routes)
exec(open('/tmp/pf_r6/mock_pre.py').read())
import torch
M.LAB = False
for k in list(M.TUNED):
    if k[0] == "moe":
        M.TUNED.pop(k)
M.TUNED[("moe", 3012)] = ("hf", 64, (128, 256, 2, 0), (128, 256, 1, 0), "b1024")
M._validate_frozen = lambda state: None
M.ATTN_CASES = ()
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = M.prepare({k: v.clone() for k, v in weights.items()})
dev = "cuda"
gen = torch.Generator(device=dev).manual_seed(3)
for T, counts in ((6000, (60, 50, 40, 33, 20, 9, 5, 2, 1)), (753, (60, 40, 30, 20, 9, 3, 1))):
    lid, w, cnt = M._lab_routing(T, counts, gen, dev)
    x = torch.randn((T, M.D_EXPERT), generator=gen, device=dev).to(torch.bfloat16)
    state["cnt"][:M.N_LOCAL].copy_(cnt)
    out = M._moe_ours(x, w, lid, state, ("hf", 64, (128, 256, 2, 0), (128, 256, 1, 0), "b1024"))
    torch.cuda.synchronize()
    ref = M._moe_reference(x, w, lid, state)
    print("T", T, "err", M._rel(out, ref), flush=True)
print("DONE")
