"""DFL slow-producer poison + exact-count test on a hooked FE copy (review).
Per bs: the DEFAULTS entry of its bucket (the table FE runs), K1 (DFL) then K2 (PDL, DFL) on a NaN-poisoned inter,
no K3: y rows of local pairs must be NaN-free, and the counters must equal exactly the K1 task count per expert
(tiles of K1's tiling x K1 row-block groups). Then zero the counters.
usage: python poison_rev.py <hooked.py> bs,... [reps] [routing]"""
import os, sys, math
import torch
PROB = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16"
sys.path.insert(0, PROB)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_local as H
from routings import make_input

mod = H.load_module(sys.argv[1])
mod.VERBOSE = False
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 5
dist = sys.argv[4] if len(sys.argv) > 4 else "normal"
w = H.local_weights()
st = mod.prepare(w)
print("mode", st["mode"], "features", {k: v for k, v in mod.FEATURES.items() if k.startswith("REV")}, flush=True)
tot_bad = 0
for bs in [int(b) for b in sys.argv[2].split(",")]:
    b = min(mod.BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))
    k1, c1, k2, c2, pdl = mod.DEFAULTS[b][:5]
    v1 = mod._vid(*k1[:5], 1, 0, k1[5], k1[6])
    v2 = mod._vid(*k2[:5], 0, 0, k2[5], k2[6])
    df = mod._dfl(pdl)
    if not df:
        print(f"bs{bs}: bucket {b} has no DF (pdl {pdl}) - skipped", flush=True)
        continue
    if not (mod._smem_ok(v1, bs) and mod._smem_ok(v2, bs)):
        print(f"bs{bs}: bucket {b} DF kernels exceed this GPU's smem (fallback3 here) - skipped", flush=True)
        continue
    nw, ks, rb, nt8 = mod.VARIANTS[v1][:4]
    adapt = mod.VARIANTS[v1][8]
    nrbg = st["w13_nrb"] // ((nw // ks) * rb)
    bad, cnt_bad = 0, 0
    for rep in range(reps):
        d = make_input(bs, dist, 4242 + bs + 1000 * rep)
        ids = d["topk_ids"].to(torch.int32).contiguous()
        x = d["hidden_states"].contiguous()
        # expected K1 task count per local expert (one pair per (token, expert))
        need = []
        for e in range(32):
            c = int((ids == e).any(dim=1).sum())
            wdt = nt8 if not adapt else min(nt8, 1 if c <= 8 else (2 if c <= 16 else 4))
            need.append(((c + 8 * wdt - 1) // (8 * wdt)) * nrbg)
        inter = torch.full((bs * 8, mod.HD), float("nan"), dtype=torch.bfloat16, device="cuda")
        y = torch.zeros((bs * 8, mod.HD), dtype=torch.float32, device="cuda")
        st["rdy"].zero_()
        torch.cuda.synchronize()
        mod._gemm1(st, v1, mod._grid(v1, bs, c1), ids, x, inter, 0, 32, False, 0, 0, 0, 0, 0, 0, dflow=df, dfl=mod._dff(pdl))
        mod._gemm2(st, v2, mod._grid(v2, bs, c2), ids, inter, y, 0, 32, True, 0, 0, 0, 0, dflow=df, v1=v1)
        torch.cuda.synchronize()
        loc = ((ids >= 0) & (ids < 32)).reshape(-1)
        nan_rows = int(torch.isnan(y[loc]).any(dim=1).sum())
        got = st["rdy"].tolist()
        bad += nan_rows > 0
        cnt_bad += got != need
        if rep == 0 or nan_rows or got != need:
            print(f"  bs{bs} rep{rep} nan_rows={nan_rows}/{int(loc.sum())} counters==K1 tasks: {got == need} "
                  f"(sum {sum(got)} vs {sum(need)})", flush=True)
        st["rdy"].zero_()
    tot_bad += bad
    print(f"bs{bs} bucket {b} pdl {pdl} K1 {mod._fmt_v(v1)} K2 {mod._fmt_v(v2)} {dist}: {bad}/{reps} runs poisoned, "
          f"{cnt_bad}/{reps} count mismatches", flush=True)
print("POISON_TOTAL", tot_bad, flush=True)
