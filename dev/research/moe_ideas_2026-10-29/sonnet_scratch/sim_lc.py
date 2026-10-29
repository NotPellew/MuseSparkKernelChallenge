import sys; sys.path.insert(0,'dev/research/moe_ideas_2026-10-29/sonnet_scratch')
import numpy as np, sim2
for bs in (1,8,16):
    base=sim2.run('p1',bs,'static',Lc=1.0)[1]
    s=[f'Lc={Lc}: {sim2.run("p1",bs,"static",Lc=Lc)[1]:.2f}' for Lc in (1.4,1.0,0.5,0.0)]
    print(f'bs{bs} static model B_done_max vs credit-lag Lc:', ' | '.join(s))
