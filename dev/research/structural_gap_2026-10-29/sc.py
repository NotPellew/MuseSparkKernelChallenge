import json,math
g=json.load(open('/tmp/gap29q.json'))
def score(p,sav):  # sav: dict load->µs saved per shape row (applied to every row of that load)
  L=g[p]['loads'];logs=[];base=[]
  for ld,v in L.items():
    sg=sum(r[1]*r[2] for r in v['rows']); us=sum(r[1]*r[3] for r in v['rows']); us2=sum(r[1]*(r[3]-sav.get(ld,0)) for r in v['rows'])
    logs.append(math.log(sg/us2)); base.append(math.log(sg/us))
  return math.exp(sum(base)/len(base)), math.exp(sum(logs)/len(logs))
loads=list(g['muse_moe_w4a16']['loads'].keys()); print(loads, list(g['muse_decode_layer']['loads'].keys()))
S={'D1 lo':[0.6,0.8,2.6,3.1,3.8,5.6],'D1 hi':[1.7,2.3,5.3,6.1,7.6,11.1],'D2 hi':[0,0,0,0,0,7.4],'all hi (V1-V3 x0.6)':[4.3,5.8,5.9,13.3,14.8,22.2],'leader-uniform':[3.4,9.0,13.2,17.3,24.4,30.0]}
for k,v in S.items():
  v=[v[0],v[2],v[3],v[1],v[4],v[5]]; m=dict(zip(loads,v))
  # map MoE load -> decode load by name order (decode1,decode16,decode32,verify1,verify16,verify32)
  b,a=score('muse_moe_w4a16',m); bd,ad=score('muse_decode_layer',dict(zip(g['muse_decode_layer']['loads'].keys(),[m[l] for l in loads])))
  print(f'{k:22s} moe {b:.4f}->{a:.4f} (+{(a/b-1)*100:.2f}%)  decode {bd:.4f}->{ad:.4f} (+{(ad/bd-1)*100:.2f}%)')
