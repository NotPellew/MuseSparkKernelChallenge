import sys; sys.path.insert(0,'dev/research/moe_ideas_2026-10-29/sonnet_scratch')
import sim2
for bs in (1,8,16):
    base=sim2.run('p1',bs,'static')
    print(f'bs{bs}: static model {base[1]:.2f} (observed {base[0]:.2f})')
    for E in (1,2,3):
        for sw in (0.0,0.25,0.5):
            g=sim2.run('p1',bs,'hyb',E=E,sw=sw,local=False)[1]; l=sim2.run('p1',bs,'hyb',E=E,sw=sw,local=True)[1]
            print(f'   E={E} sw={sw}: cross-job pool {g:.2f} (gain {base[1]-g:+.2f}) | job-LOCAL pool {l:.2f} (gain {base[1]-l:+.2f})')
