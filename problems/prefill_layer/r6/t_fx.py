# usage: t_fx.py CAND.py  -- local (sm_120, mocks) prepare + direct MoE checks of fu/hf vs the torch reference
exec(open('/tmp/pf_r6/mock_pre.py').read())
import time
M.LAB = os.environ.get("LABRUN", "0") == "1"
if M.LAB:
    M.LAB_BUDGET_S = float(os.environ.get("LABB", "120"))
weights = reference.generate_weights(reference.WEIGHTS_SEED)
t0 = time.time()
state = M.prepare({k: v.clone() for k, v in weights.items()})
print(f"prepare {time.time()-t0:.1f}s plan moe", {k: v for k, v in state["tuned"].items() if k[0] == "moe"}, flush=True)
dev = "cuda"
gen = torch.Generator(device=dev).manual_seed(5)
for T, counts in ((1, (1,)), (7, (3, 2, 1)), (64, (40, 20, 9)), (300, (150, 62, 58, 25, 17, 10, 4, 3, 2, 2, 1)),
                  (753, (470, 206, 198, 84, 57, 36, 11, 8, 7, 6, 5, 5, 3, 2)),
                  (1506, (940, 412, 396, 168, 114, 72, 22, 16, 14, 12, 10, 10, 6, 4)),
                  (3012, (1819, 922, 762, 430, 293, 204, 72, 44, 36, 16, 15, 11, 8, 6, 2, 1)),
                  (4096, (2000, 1200, 900, 400, 100, 60, 30, 9, 3))):
    lid, w, cnt = M._lab_routing(T, counts, gen, dev)
    x = torch.randn((T, M.D_EXPERT), generator=gen, device=dev).to(torch.bfloat16)
    ref = M._moe_reference(x, w, lid, state)
    res = []
    for ch in (("fu", "auto"), ("fu", "b1024"), ("fu", "b1024n4"), ("hf", 128) + M.LAB_Q + ("b1024",) if hasattr(M, "LAB_Q") else ("hf", 128, (128, 256, 2, 0), (128, 256, 1, 0), "b1024"),
               ("hf", 64, (128, 256, 2, 0), (128, 256, 1, 0), "b256")):
        state["cnt"][:M.N_LOCAL].copy_(cnt)
        out = M._moe_ours(x, w, lid, state, ch)
        torch.cuda.synchronize()
        res.append(f"{ch[0]}{ch[1]}{'/' + ch[-1] if ch[0] == 'hf' else ''} {M._rel(out, ref):.2e}{'' if torch.isfinite(out).all() else ' NONFINITE'}")
    print(f"T={T}: " + " | ".join(res), flush=True)
    del x, ref
    torch.cuda.empty_cache()
print("DONE")
