"""Stress the align kernel: random per-expert counts -> compare total/base/bexp with torch. usage: <cand.py> <runs> <num_warps>
(round-2 finding: the round-1/r2a-r2b kernel, which zeroed cnt after loading it, fails 1144/1500 at 16 warps on sm_120;
the fixed kernel 0/1500 at 4/8/16/32 warps)."""
import sys, importlib.util, torch, triton
spec = importlib.util.spec_from_file_location("c", sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
dev = "cuda"
gen = torch.Generator(device=dev).manual_seed(0)
T = 16384; n_routes = T * 8; bm = 128
max_blocks = triton.cdiv(n_routes + 32 * (bm - 1), bm)
cnt = torch.zeros(64, dtype=torch.int32, device=dev); cur = torch.zeros(32, dtype=torch.int32, device=dev)
bad = 0; runs = int(sys.argv[2]); NW = int(sys.argv[3])
for it in range(runs):
    c = torch.randint(0, 3000, (32,), generator=gen, device=dev, dtype=torch.int32)
    c[torch.randint(0, 32, (8,), generator=gen, device=dev)] = 0
    cnt[:32].copy_(c); cnt[32:].zero_()
    sorted_ids = torch.empty(max_blocks * bm, dtype=torch.int32, device=dev)
    bexp = torch.empty(max_blocks, dtype=torch.int32, device=dev)
    total = torch.empty(1, dtype=torch.int32, device=dev)
    base = torch.empty(64, dtype=torch.int32, device=dev)
    M._align_kernel[(1,)](cnt, cur, base, sorted_ids, bexp, total, n_routes, max_blocks, E=32, BM=bm, PADW=bm, num_warps=NW)
    padded = (c + bm - 1) // bm * bm
    end = torch.cumsum(padded, 0); start = end - padded
    ok = int(total) == int(padded.sum()) and torch.equal(base[:32], start.int()) and torch.equal(base[32:], c)
    nb = int(padded.sum()) // bm
    exp_b = torch.repeat_interleave(torch.arange(32, device=dev), (padded // bm).long())
    ok &= torch.equal(bexp[:nb].long(), exp_b)
    if not ok:
        bad += 1
        if bad <= 3: print("MISMATCH at", it, "total", int(total), int(padded.sum()))
print(f"{bad}/{runs} align mismatches")
