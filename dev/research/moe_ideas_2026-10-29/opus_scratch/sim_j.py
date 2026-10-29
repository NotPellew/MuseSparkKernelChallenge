"""CPU: distribution of local jobs J and tokens per job under reference.generate_input (ep8, busiest), bs 1 / 8 / 16."""
import sys, collections
sys.path.insert(0, '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16')
import torch
import reference as R
torch.set_num_threads(4)
for bs in (1, 8, 16):
    Js, pairs, maxc = [], [], []
    for seed in range(400):
        d = R.generate_input(bs, 'ep8', seed, device='cpu')
        ids = d['topk_ids'].flatten()
        loc = ids[(ids >= 0) & (ids < 32)]
        cnt = torch.bincount(loc, minlength=32)
        c = cnt[cnt > 0]
        J = int(((c + 7) // 8).sum()) if bs > 4 else int((c > 0).sum())   # MID / TINY2 split at > 8 tokens (TINY2: M<=8 never)
        Js.append(J); pairs.append(int(c.sum())); maxc.append(int(c.max()))
    h = collections.Counter(Js)
    print(f'bs{bs}: J mean {sum(Js)/len(Js):.2f}  dist {sorted(h.items())}  pairs mean {sum(pairs)/len(pairs):.1f}  max tokens/expert mean {sum(maxc)/len(maxc):.2f}')
