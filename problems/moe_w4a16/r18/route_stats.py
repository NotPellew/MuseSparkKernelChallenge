import sys, os, math
sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16")
import torch, reference
G = 264
cfgs = {16: dict(k1=(4,2,1), k2=(2,2,1)), 32: dict(k1=(2,2,1), k2=(2,2,1)), 8: dict(k1=(4,2,1), k2=(4,2,1)), 1: dict(k1=(8,2,1), k2=(4,1,1))}
E13 = 8192*4096//2 + 8192*256   # bytes per expert W13 codes+scales
E2 = 4096*4096//2 + 4096*256
for bs in (1, 8, 16, 32):
    rows = []
    for seed in range(300):
        d = reference.generate_input(bs, "ep8", seed=seed)
        ids = d["topk_ids"]
        loc = ids[(ids >= 0) & (ids < 32)]
        cnt = torch.bincount(loc.long(), minlength=32).tolist()
        nz = [c for c in cnt if c > 0]
        ne = len(nz); pairs = sum(nz)
        out = [ne, pairs]
        for k in ("k1", "k2"):
            ks, rb, nt8 = cfgs[bs][k]
            rbg = 8 // ks
            nrb = 512 if k == "k1" else 256
            nrbg = nrb // (rbg * rb)
            tiles = sum((c + 8*nt8 - 1)//(8*nt8) for c in nz)
            T = tiles * nrbg
            out += [T, T / G, math.ceil(T / G)]
        rows.append(out)
    import statistics as st
    ne = [r[0] for r in rows]; pr = [r[1] for r in rows]
    k1T = [r[2] for r in rows]; k1q = [r[4] / r[3] for r in rows]
    k2T = [r[5] for r in rows]; k2q = [r[7] / r[6] for r in rows]
    b13 = [r[0]*E13/1e6 for r in rows]; b2 = [r[0]*E2/1e6 for r in rows]
    med = st.median
    print(f"bs{bs}: experts mean {st.mean(ne):.2f} med {med(ne)} min {min(ne)} max {max(ne)} | pairs mean {st.mean(pr):.1f} | "
          f"K1 tasks mean {st.mean(k1T):.0f} tasks/CTA mean {st.mean([r[3] for r in rows]):.2f} quant ceil/avg mean {st.mean(k1q):.3f} | "
          f"K2 tasks mean {st.mean(k2T):.0f} per CTA {st.mean([r[6] for r in rows]):.2f} quant {st.mean(k2q):.3f} | "
          f"W13 MB mean {st.mean(b13):.1f} W2 MB {st.mean(b2):.1f} floor@3.6 {st.mean(b13)/3.6:.1f}+{st.mean(b2)/3.6:.1f} us")
    # histogram of ne
    h = {}
    for x in ne: h[x] = h.get(x, 0) + 1
    print("   experts hist", dict(sorted(h.items())))
    # tile-count histogram (experts with >8 tokens)
    big = []
    for seed in range(50):
        d = reference.generate_input(bs, "ep8", seed=seed)
        ids = d["topk_ids"]; loc = ids[(ids >= 0) & (ids < 32)]
        cnt = sorted([c for c in torch.bincount(loc.long(), minlength=32).tolist() if c > 0], reverse=True)
        if seed < 4: print("   seed", seed, cnt)
