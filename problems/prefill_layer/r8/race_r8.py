"""compute-sanitizer target: round-8 Triton kernels (persistent dequant, recompute boundary pair, quack pre-gather).
usage: compute-sanitizer --tool racecheck python r8/race_r8.py CAND.py"""
import importlib.util, sys, torch
spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(1)
E = 4
wr = torch.randint(0, 256, (E, 256, 512), dtype=torch.uint8, device=dev, generator=g)
ws = torch.randint(0x30, 0x48, (E, 256, 64), dtype=torch.uint8, device=dev, generator=g).view(torch.float8_e4m3fn)
cnt = torch.tensor([3, 0, 5, 0], dtype=torch.int32, device=dev)
ref = torch.full((E, 256, 1024), float("nan"), dtype=torch.bfloat16, device=dev)
M._dequant(wr, ws, ref, (32, 256, 4), cnt)
for cfg in ((32, 512, 4), (64, 512, 8), (32, 256, 4, 2), (32, 512, 4, 1), (64, 256, 8, 1)):
    out = torch.full_like(ref, float("nan"))
    M._dequant(wr, ws, out, cfg, cnt)
    torch.cuda.synchronize()
    print(cfg, "exact", bool(torch.equal(out[[0, 2]], ref[[0, 2]])), "cold untouched", bool(torch.isnan(out[[1, 3]]).all()), flush=True)
T, H = 37, M.HIDDEN
a = torch.randn((T, H), device=dev, generator=g).to(torch.bfloat16)
f = torch.randn((T, H), device=dev, generator=g).to(torch.bfloat16)
s = torch.randn((T, H), device=dev, generator=g)
vec = lambda: torch.rand(H, device=dev, generator=g) + 0.5
al1, be1, al2, be2 = vec(), vec(), vec(), vec()
w1, w2, w3 = ((0.1 * torch.randn(H, device=dev, generator=g)).to(torch.bfloat16) for _ in range(3))
h0, o0, h1, o1 = (torch.empty((T, H), dtype=torch.bfloat16, device=dev) for _ in range(4))
s1, s20, s21 = (torch.empty((T, H), dtype=torch.float32, device=dev) for _ in range(3))
rs = torch.empty(T, dtype=torch.float32, device=dev)
M._boundary_kernel[(T,)](a, s, h0, s1, al1, be1, al1, w1, M.POST_NORM_EPS, M.RMS_EPS, H=H, POSTW=False, num_warps=16)
M._boundary_kernel[(T,)](f, s1, o0, s20, al2, be2, w2, w3, M.POST_NORM_EPS, M.RMS_EPS, H=H, POSTW=True, num_warps=16)
M._bnd1_rc_kernel[(T,)](a, s, h1, rs, al1, be1, w1, M.POST_NORM_EPS, M.RMS_EPS, H=H, num_warps=16)
M._bnd2_rc_kernel[(T,)](f, a, rs, s, o1, s21, al1, be1, al2, be2, w2, w3, M.POST_NORM_EPS, M.RMS_EPS, H=H, num_warps=16)
torch.cuda.synchronize()
print("rc pair bit-identical", bool(torch.equal(h0, h1) and torch.equal(o0, o1) and torch.equal(s20, s21)), flush=True)
if hasattr(M, "_qgather_kernel"):
    x = torch.randn((50, 4096), device=dev, generator=g).to(torch.bfloat16)
    idx = torch.randint(0, 50, (80,), device=dev, generator=g, dtype=torch.int64).int()
    cu = torch.zeros(M.N_LOCAL + 1, dtype=torch.int32, device=dev)
    cu[3:] = 61
    xs = torch.full((80, 4096), float("nan"), dtype=torch.bfloat16, device=dev)
    M._qgather_kernel[(20,)](x, idx, cu, xs, E=M.N_LOCAL, K=4096, BR=4, num_warps=4)
    torch.cuda.synchronize()
    print("gather ok", bool(torch.equal(xs[:61], x[idx[:61].long()])), "tail untouched", bool(torch.isnan(xs[61:]).all()), flush=True)
print("DONE")
