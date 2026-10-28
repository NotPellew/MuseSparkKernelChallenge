import json,glob,statistics as S,math,sys,os
def short(t):
    b=t.split(',')[0].replace('batch ','b'); l='sl' if 'sliding' in t else 'fu'; q='q8' if 'q_len 8' in t else ''
    return f"{b}{l}{q}"
def load(d):
    out={}
    for k in ('aa','ab'):
        bl=[]
        for f in sorted(glob.glob(f"{d}/{k}/block_*.json")):
            j=json.load(open(f)); bl.append(j)
        out[k]=bl
    return out
def analyze(d):
    D=load(d); print("=====",d, "B:", D['ab'][0]['_meta']['B'].split('/')[-1] if D['ab'] else None)
    shapes=[s for s in D['ab'][0] if s!='_meta']
    print(f"{'shape':10s} {'AA all':>7s} {'AA AB':>7s} {'AA BA':>7s} | {'AB all':>7s} {'AB AB':>7s} {'AB BA':>7s} | {'AB-AA':>6s}  posB1st posB2nd(AB)  A_med")
    rows=[]
    for s in shapes:
        r={}
        for k in ('aa','ab'):
            per=[];perAB=[];perBA=[];p1=[];p2=[]
            for j in D[k]:
                A=j[s]['A'];B=j[s]['B'];rat=[b/a for a,b in zip(A,B)]
                m=S.median(rat); per.append(m)
                (perAB if j['_meta']['order']=='AB' else perBA).append(m)
                first=j['_meta']['order'][0]
                for i,x in enumerate(rat):
                    bfirst=(first=='B')==(i%2==0)
                    (p1 if bfirst else p2).append(x)
            gm=lambda v: math.exp(sum(map(math.log,v))/len(v))
            r[k]=(gm(per),gm(perAB),gm(perBA),S.median(p1),S.median(p2),per)
        amed=S.median([S.median(j[s]['A']) for j in D['ab']])
        print(f"{short(s):10s} {r['aa'][0]:7.4f} {r['aa'][1]:7.4f} {r['aa'][2]:7.4f} | {r['ab'][0]:7.4f} {r['ab'][1]:7.4f} {r['ab'][2]:7.4f} | {100*(r['ab'][0]/r['aa'][0]-1):+6.2f}%  {r['ab'][3]:.4f} {r['ab'][4]:.4f}  {amed:7.1f}")
        rows.append((short(s),r))
    return rows
res={}
for d in sys.argv[1:]:
    res[d]=analyze(d)
json.dump({d:{s:{k:list(v[5]) for k,v in r.items()} for s,r in rows} for d,rows in res.items()},open('/tmp/kl_ab_perblock.json','w'))
