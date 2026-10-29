import sys, json
sys.path.insert(0,'problems/moe_w4a16')
import torch, reference
S={1: 8498658049937637325, 8: 8498727295477810651, 16: 8498681131784361766}
out={}
for bs,seed in S.items():
    d=reference.generate_input(bs,"ep8",seed=seed,dist="normal",device="cuda")
    ids=d['topk_ids'].cpu().numpy()
    local=[(t,s,int(e)) for t in range(ids.shape[0]) for s,e in enumerate(ids[t]) if 0<=e<32]
    ex={}
    for t,s,e in local: ex[e]=ex.get(e,0)+1
    out[bs]={'experts_sorted':sorted(ex), 'tokens_per_expert':[ex[e] for e in sorted(ex)]}
    print(bs, out[bs])
json.dump(out,open('dev/research/moe_ideas_2026-10-29/sonnet_scratch/routing.json','w'))
