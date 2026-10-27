import sys, torch
sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/h200_lab")
import exp_cuda as E
m = E._ext()
o = torch.zeros(70 * 16 * 256, device="cuda")
for N in (1024, 16384):
    for S in (1, 2, 4, 8, 16):
        for mode in (0, 1):
            n = m.occ_clusters(S, N * 4, 256)
            if n <= 0: print("occ", S, n); continue
            rc = m.dsmem_launch(o, S, min(n, 70 // S), 256, N, 2, mode); torch.cuda.synchronize(); print("dsmem", N, S, mode, rc)
x = torch.ones((1 << 20) + 37, dtype=torch.int32, device="cuda"); s = torch.zeros(16, dtype=torch.int32, device="cuda")
for vec, U in ((4, 1), (4, 8), (8, 4), (16, 1), (16, 2), (16, 4), (16, 8)):
    rc = m.dram_read(x[:(1 << 20)], s, vec, U, 70, 256); torch.cuda.synchronize(); print("rd", vec, U, rc)
print("OK")
