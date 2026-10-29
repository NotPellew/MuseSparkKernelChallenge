#!/usr/bin/env python3
"""12-bit HBM-floor bound for muse_bf16_proj (KernelLab, 2026-10-29r). CPU only.
Data: judge medians of board job 9217ec59 (us; the judge already subtracts ~4 us graph fixed cost).
Score = geomean over 6 loads of (sum SGLang us / sum ours us); all 30 shapes weight 62.
Model per shape: t = R + max(bytes/BW, 2*m*n*k/(PEAK*eff)); 12-bit bytes = 1.5*n*k; bf16 = 2*n*k;
router stays fp32 hi+lo (4*n*k bytes). Shapes already faster than the model keep their measured time.
"""
import math,itertools
BW=4.45e12; PEAK=989e12
ROWS={'decode 1': [('qkv_gate', 13.89, 9.45), ('o', 6.88, 5.1), ('pooler', 20.61, 13.25), ('unpooler', 7.07, 3.94), ('router', 10.27, 3.66)], 'decode 16': [('qkv_gate', 13.71, 10.03), ('o', 6.59, 5.3), ('pooler', 21.12, 14.18), ('unpooler', 18.24, 13.44), ('router', 14.93, 4.29)], 'decode 32': [('qkv_gate', 13.92, 12.03), ('o', 6.72, 5.85), ('pooler', 21.31, 16.14), ('unpooler', 18.56, 15.64), ('router', 15.39, 5.17)], 'verify 1': [('qkv_gate', 14.27, 9.54), ('o', 6.78, 5.28), ('pooler', 21.02, 13.82), ('unpooler', 7.17, 4.53), ('router', 26.02, 3.79)], 'verify 16': [('qkv_gate', 17.07, 13.94), ('o', 7.26, 6.76), ('pooler', 24.83, 20.53), ('unpooler', 19.84, 18.91), ('router', 16.19, 6.1)], 'verify 32': [('qkv_gate', 19.71, 17.59), ('o', 8.93, 8.51), ('pooler', 28.78, 24.79), ('unpooler', 24.35, 23.33), ('router', 17.5, 8.23)]}
M={'decode 1':1,'decode 16':16,'decode 32':32,'verify 1':8,'verify 16':128,'verify 32':256}
def nk(l,m):
    if l=='unpooler': return (1024,4096) if m in (1,8) else (8192,4096)
    return {'qkv_gate':(2304,8192),'o':(8192,1024),'pooler':(4096,8192),'router':(256,8192)}[l]
def model(l,m,R,eff,bpw):
    n,k=nk(l,m); b=n*k*(4 if l=='router' else bpw)
    return R+max(b/BW*1e6, 2*m*n*k/(PEAK*eff)*1e6)
def group(l,m):
    if l=='router': return 'c'
    return 'a' if m<=32 else 'b'
def score(on,R=1.5,eff=0.75,bpw=1.5):
    ls={}
    for ld,rs in ROWS.items():
        m=M[ld]; sg=sum(r[1] for r in rs); us=0
        for l,s,t in rs:
            if group(l,m) in on: t=min(t,model(l,m,R,eff,bpw))
            us+=t
        ls[ld]=sg/us
    return math.exp(sum(map(math.log,ls.values()))/6),ls
def report(R,eff):
    base=score('',R,eff)[0]; full=score('abc',R,eff)[0]
    print(f"R={R} eff={eff}: measured {base:.4f} -> a+b+c at floor {full:.4f}")
    for g in 'abc': print(f"  {g} alone: {score(g,R,eff)[0]:.4f}")
    for p in ('abc','cba'):
        cur='';out=[]
        for g in p: cur+=g; out.append(f"+{g} {score(cur,R,eff)[0]:.4f}")
        print('  order '+p+': '+'  '.join(out))
    sh={g:0.0 for g in 'abc'}; perms=list(itertools.permutations('abc'))
    for p in perms:
        cur=''; s0=math.log(base)
        for g in p:
            cur+=g; s1=math.log(score(cur,R,eff)[0]); sh[g]+=(s1-s0)/len(perms); s0=s1
    tot=math.log(full/base)
    print('  Shapley share of the log gain: '+'  '.join(f"{g} {100*sh[g]/tot:.1f} pct" for g in 'abc'))
if __name__=='__main__':
    print('measured', round(score('')[0],4), {k:round(v,3) for k,v in score('')[1].items()})
    for R in (1.5,2.0):
        for eff in (1.0,0.75): report(R,eff)
    print('fixed cost R sweep (a+b+c at floor, eff 0.75):', {R:round(score('abc',R,0.75)[0],4) for R in (0,0.5,1.0,1.5,2.0,2.5,3.0)})
    print('m>=128 only (b), R 1.5 eff 0.75:')
    for bpw,name in ((2.0,'bf16 at floor'),(1.5,'12-bit at floor')):
        s,ls=score('b',1.5,0.75,bpw); print(f"  {name}: score {s:.4f}  v16 {ls['verify 16']:.3f}  v32 {ls['verify 32']:.3f}")
    print('per shape m>=128 (R 1.5, eff 0.75): measured / bf16 floor / 12-bit floor / tensor-only us')
    for ld in ('verify 16','verify 32'):
        m=M[ld]
        for l,s,t in ROWS[ld]:
            n,k=nk(l,m)
            print(f"  m{m} {l:9s} {t:6.2f} {model(l,m,1.5,0.75,2):6.2f} {model(l,m,1.5,0.75,1.5):6.2f} {2*m*n*k/(PEAK*0.75)*1e6:6.2f}")
    print('per shape m<=32 (R 1.5): measured / 12-bit floor / gap us')
    for ld in ('decode 1','decode 16','decode 32','verify 1'):
        m=M[ld]
        for l,s,t in ROWS[ld]:
            f=model(l,m,1.5,0.75,1.5); print(f"  {ld:9s} {l:9s} {t:6.2f} {f:6.2f} {t-f:+6.2f}")
