"""CPU: routing statistics at the scored + nearby shapes (distinct local experts, pairs per expert, max pairs)."""
import sys, torch
sys.path.insert(0, ".")
import reference as R
torch.set_num_threads(4)
for bs in [1, 8, 16, 32, 64, 128, 256]:
    E, P, MX, C = [], [], [], {}
    for seed in range(200):
        d = R.generate_input(bs, "ep8", seed, device="cpu")
        ids = d["topk_ids"].flatten()
        loc = ids[ids < 32]
        cnt = torch.bincount(loc, minlength=32)
        nz = cnt[cnt > 0]
        E.append(len(nz)); P.append(int(loc.numel())); MX.append(int(nz.max()))
        for c in nz.tolist():
            C[c] = C.get(c, 0) + 1
    tot = sum(C.values())
    le8 = sum(v for c, v in C.items() if c <= 8) / tot
    w8 = sum(v * c for c, v in C.items() if c <= 8) / sum(v * c for c, v in C.items())
    print(f"bs{bs:4d} experts mean {sum(E)/len(E):5.2f} min {min(E):2d} max {max(E):2d} | pairs mean {sum(P)/len(P):6.1f}"
          f" | max pairs/expert mean {sum(MX)/len(MX):5.1f} max {max(MX):3d} | experts with c<=8 {le8:.2f}")
