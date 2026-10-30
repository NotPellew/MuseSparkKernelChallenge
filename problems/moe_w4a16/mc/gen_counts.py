# per-expert token counts (local experts 0-31) for the mc prototype: official reference.generate_input, this GPU's RNG
import sys, torch
sys.path.insert(0, 'problems/moe_w4a16'); import reference as R
cases = [(bs, s) for bs in (1, 8, 16, 32, 128, 256) for s in (50000, 50001, 50002)]
cases += [(256, 263009), (256, 135084), (256, 4498)]
with open('problems/moe_w4a16/mc/counts.txt', 'w') as f:
    for bs, s in cases:
        ids = R.generate_input(bs, 'ep8', seed=s, dist='normal', device='cuda')['topk_ids']
        c = torch.bincount(ids[(ids >= 0) & (ids < 32)].long(), minlength=32).tolist()
        extra = sum(max(0, (x + 63) // 64 - 1) for x in c)
        f.write(f"{bs} {s} {extra} " + " ".join(map(str, c)) + "\n")
        print(bs, s, 'extra', extra, 'max', max(c))
