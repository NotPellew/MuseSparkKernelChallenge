import sys, math, statistics as st
sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16")
import torch, reference
G = 264
def tiles(cnts, nt8, adapt):
    t = 0
    for c in cnts:
        w = nt8
        if adapt: w = min(nt8, 1 if c <= 8 else (2 if c <= 16 else 4))
        t += (c + 8*w - 1)//(8*w)
    return t
for bs in (8, 16, 32, 64):
    r = {k: [] for k in ("ne", "t1", "a2", "a4", "maxc")}
    for seed in range(300):
        d = reference.generate_input(bs, "ep8", seed=seed)
        ids = d["topk_ids"]; loc = ids[(ids >= 0) & (ids < 32)]
        cnts = [c for c in torch.bincount(loc.long(), minlength=32).tolist() if c > 0]
        r["ne"].append(len(cnts)); r["t1"].append(tiles(cnts,1,0)); r["a2"].append(tiles(cnts,2,1)); r["a4"].append(tiles(cnts,4,1)); r["maxc"].append(max(cnts))
    m = st.mean
    print(f"bs{bs}: experts {m(r['ne']):.2f} maxcnt mean {m(r['maxc']):.1f} | tiles W1 {m(r['t1']):.2f} a2 {m(r['a2']):.2f} a4 {m(r['a4']):.2f} | "
          f"tiles/expert W1 {m(r['t1'])/m(r['ne']):.3f} a2 {m(r['a2'])/m(r['ne']):.3f} a4 {m(r['a4'])/m(r['ne']):.3f} | frac seeds with maxc>8: {m([1 if x>8 else 0 for x in r['maxc']]):.2f}")
    for name, nrbg in (("K1 k2 (nrbg64)", 64), ("K1 k4 (nrbg128)", 128), ("K2 k2 (nrbg32)", 32), ("K2 k4 (nrbg64)", 64)):
        for tk in ("t1", "a2"):
            T = [t*nrbg for t in r[tk]]
            q = m([math.ceil(x/G)/(x/G) for x in T])
            print(f"   {name} {tk}: tasks {m(T):.0f} per CTA {m(T)/G:.2f} quant {q:.3f} max-CTA tasks mean {m([math.ceil(x/G) for x in T]):.2f}")
