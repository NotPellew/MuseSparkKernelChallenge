import sys, math, statistics as st
sys.path.insert(0, sys.argv[1])
import torch
from reference import generate_input
for bs in (1, 8, 16, 32, 128, 256):
    rows = []
    for seed in range(40):
        d = generate_input(bs, "ep8", seed=1000 + seed, device="cpu")
        ids = d["topk_ids"].flatten()
        loc = ids[(ids >= 0) & (ids < 32)]
        cnt = torch.bincount(loc, minlength=32)
        n = cnt[cnt > 0].tolist()
        E = len(n); P = sum(n)
        rows.append(dict(E=E, P=P, mx=max(n),
            t8=sum(math.ceil(x / 8) for x in n), t16=sum(math.ceil(x / 16) for x in n),
            t32=sum(math.ceil(x / 32) for x in n), t64=sum(math.ceil(x / 64) for x in n),
            gt8=sum(1 for x in n if x > 8), gt16=sum(1 for x in n if x > 16), gt32=sum(1 for x in n if x > 32),
            hot=sorted(n, reverse=True)[:4]))
    m = lambda k: st.mean(r[k] for r in rows)
    print(f"bs{bs}: experts {m('E'):.2f} pairs {m('P'):.1f} max {m('mx'):.1f} | sum ceil(n/8) {m('t8'):.1f} /16 {m('t16'):.1f} /32 {m('t32'):.1f} /64 {m('t64'):.1f} | experts >8 {m('gt8'):.2f} >16 {m('gt16'):.2f} >32 {m('gt32'):.2f} | hot4 e.g. {rows[0]['hot']} {rows[1]['hot']} {rows[2]['hot']}")
