"""CPU: virtual-expert overhead if tiles are capped at NT tokens: sum ceil(c/NT) / experts; plus hist of c."""
import sys, torch
sys.path.insert(0, ".")
import reference as R
torch.set_num_threads(4)
for bs in [1, 8, 16, 32, 64, 128]:
    E = 0; V = {4: 0, 8: 0, 16: 0, 32: 0}; S = 0
    hist = [0] * 9
    for seed in range(300):
        d = R.generate_input(bs, "ep8", seed, device="cpu")
        ids = d["topk_ids"].flatten()
        cnt = torch.bincount(ids[ids < 32], minlength=32)
        nz = cnt[cnt > 0].tolist()
        E += len(nz)
        for nt in V:
            V[nt] += sum((c + nt - 1) // nt for c in nz)
        for c in nz:
            hist[min(c, 8)] += 1
    print(f"bs{bs:4d} E {E/300:5.2f} | groups/E: " + " ".join(f"NT{nt}={V[nt]/E:.3f}" for nt in V)
          + " | c hist 1..8+: " + " ".join(f"{h/E:.2f}" for h in hist[1:]))
