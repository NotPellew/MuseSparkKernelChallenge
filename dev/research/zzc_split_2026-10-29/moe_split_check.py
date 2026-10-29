# validation of the counting rule against the KB (M-SPLIT-REREAD: CPU sim 1.41 extra reads per bs256 call, 72 % split)
import sys, torch
sys.path.insert(0, 'problems/moe_w4a16'); import reference as R
for bs in (128, 256):
    ex = []
    for s in range(300):
        ids = R.generate_input(bs, 'ep8', seed=50000 + s, dist='normal', device='cuda')['topk_ids']
        c = torch.bincount(ids[(ids >= 0) & (ids < 32)].long(), minlength=32)
        ex.append(int(((c + 63) // 64 - 1).clamp(min=0).sum()))
    t = torch.tensor(ex, dtype=torch.float)
    print(f'moe bs{bs}: extra reads mean {t.mean():.2f}, P(>=1) {(t>=1).float().mean():.2f}', flush=True)
