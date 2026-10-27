"""racecheck / memcheck target: ck setup + scatter + K1 + K2 on random fx-layout weights (no reference weights)"""
import importlib.util, os, sys
HERE = '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer'
sys.path.insert(0, HERE)
import torch
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
M.CK_SMEM_LOCAL = 99 * 1024
dev = "cuda"
E = 8  # only 8 local experts worth of weights (routing uses experts 0..len(counts)-1)
state = {"cnt": torch.zeros(64, dtype=torch.int32, device=dev)}
for name, rows in (("w13", 8192), ("w2", 4096)):
    nrb = rows // 16
    state[f"fx_{name}_q"] = torch.randint(-2**31, 2**31 - 1, (32, nrb, 64, 32, 4), dtype=torch.int32, device=dev) if False else \
        torch.randint(0, 2**30, (E, nrb, 64, 32, 4), dtype=torch.int32, device=dev)
    state[f"fx_{name}_s"] = torch.randint(0x30, 0x48, (E, nrb, 16, 16, 16), dtype=torch.uint8, device=dev)
    state[f"fx_{name}_gs"] = torch.rand(32, device=dev) + 0.5
    state[f"fx_{name}_nrb"] = nrb
state["fx_zrow"] = torch.zeros(4096, dtype=torch.bfloat16, device=dev)
M._ck_build()
T = int(os.environ.get("T", "200"))
counts = tuple(int(c) for c in os.environ.get("COUNTS", "130,70,9,1").split(","))
lid = torch.full((T, 8), -1, dtype=torch.int32)
g = torch.Generator().manual_seed(1)
for e, c in enumerate(counts):
    lid[torch.randperm(T, generator=g)[:c], e] = e
lid = lid.reshape(-1).to(dev)
cnt = torch.bincount(lid[lid >= 0].long(), minlength=32).int()
state["cnt"][:32].copy_(cnt)
x = (torch.randn((T, 4096), device=dev) * 0.1).to(torch.bfloat16)
vs = [int(v) for v in os.environ.get("VS", "0,1").split(",")]
thr = int(os.environ.get("THR", "200"))
for i in range(0, len(vs), 2):
    y, posc = M._ck_y(x, lid, state, thr, vs[i], vs[i + 1])
    torch.cuda.synchronize()
    print("ok", M.CK_VARIANTS[vs[i]], float(y[posc[posc >= 0].long()].abs().mean()), flush=True)
