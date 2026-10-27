import math
sg = dict(bs1=77.74, bs16=188.64, bs32=197.38, bs8=141.44, bs128=459.42, bs256=623.90)
bd = dict(bs1=34.32, bs16=114.28, bs32=142.37, bs8=82.28, bs128=257.42, bs256=356.05)
def geo(t): return math.exp(sum(math.log(sg[k]/t[k]) for k in sg)/6)
stages = {
 'S3lite(A1)': dict(c=dict(bs1=-1.5,bs16=-1.5,bs32=-1.5,bs8=-1.5,bs128=-6,bs256=-12),
                   lo=dict(bs1=-0.5,bs16=-0.5,bs32=-0.5,bs8=-0.5,bs128=-2,bs256=-4),
                   hi=dict(bs1=-4,bs16=-3,bs32=-3,bs8=-3,bs128=-10,bs256=-20)),
 'wide(A2)':   dict(c=dict(bs128=-3,bs256=-12), lo=dict(), hi=dict(bs128=-15,bs256=-45)),
 'engine(C)':  dict(c=dict(bs128=-8,bs256=-20), lo=dict(), hi=dict(bs128=-20,bs256=-45)),
 'PX(D)':      dict(c=dict(bs1=-2,bs16=-1,bs32=-1,bs8=-1), lo=dict(), hi=dict(bs1=-4,bs16=-3,bs32=-3,bs8=-3)),
}
for case in ('c','lo','hi'):
    t = dict(bd); out=[f'board {geo(t):.3f}']
    for n,s in stages.items():
        for k,v in s[case].items(): t[k]+=v
        out.append(f'{n} {geo(t):.3f} ' + '/'.join(f'{t[k]:.1f}' for k in sg))
    print(case, ' | '.join(out))
# single-stage alone
for n,s in stages.items():
    t=dict(bd)
    for k,v in s['c'].items(): t[k]+=v
    print('alone', n, f'{geo(t):.3f}')
# a4both measured alone (C5): bs256 FULL -4.76 mean -> judged x1.057
t=dict(bd); t['bs256']-=4.76*1.057; print('a4both', f'{geo(t):.3f}')
for tb in (3.5,3.7,4.0):
    pass
