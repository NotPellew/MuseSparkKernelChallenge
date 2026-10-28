import json,math,statistics as S
import sys; sys.path.insert(0,"dev/tools"); import abstat as A
D=json.load(open('/tmp/kl_ab_perblock.json'))
for d,sh in D.items():
    print("=====",d)
    ps={}
    rows=[]
    for s,r in sh.items():
        a=[math.log(x) for x in r['aa']]; b=[math.log(x) for x in r['ab']]
        corr=math.exp(S.mean(b)-S.mean(a))
        def one(v):
            se=S.stdev(v)/math.sqrt(len(v)); t=S.mean(v)/se; return A._t_sf2(abs(t),len(v)-1)
        va,vb=S.variance(a)/len(a),S.variance(b)/len(b); t=(S.mean(b)-S.mean(a))/math.sqrt(va+vb)
        df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1)); p=A._t_sf2(abs(t),int(df))
        p1=one(b); pa=one(a)
        ps[s]=p; rows.append((s,math.exp(S.mean(a)),pa,math.exp(S.mean(b)),p1,corr,p))
    # holm
    order=sorted(ps,key=ps.get); m=len(order); sig={}; stop=False
    for i,s in enumerate(order):
        if not stop and ps[s]<=0.05/(m-i): sig[s]=True
        else: stop=True; sig[s]=False
    print(f"{'shape':8s} {'AA':>7s} {'p_AA':>7s} {'AB':>7s} {'p_AB':>7s} {'AB/AA':>7s} {'p_welch':>8s} holm")
    for s,aa,pa,ab,p1,c,p in rows: print(f"{s:8s} {aa:7.4f} {pa:7.4f} {ab:7.4f} {p1:7.4f} {c:7.4f} {p:8.4f} {sig[s]}")
