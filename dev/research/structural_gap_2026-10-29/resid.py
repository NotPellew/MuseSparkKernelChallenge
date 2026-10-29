import json,math
g=json.load(open('/tmp/gap29q.json'))
P=['muse_bf16_proj','muse_attention_decode','muse_moe_w4a16','muse_decode_layer','muse_prefill_layer']
LB={p:json.load(open(f'lb_{p}.json')) for p in P}
D={p:{r['team']:r for r in LB[p]['rows']} for p in P}
ours={p:g[p]['ours'] for p in P}
loads=list(g['muse_decode_layer']['loads'].keys())
def comp(ld):
  b=sum(r[3] for r in g['muse_bf16_proj']['loads'][ld]['rows'])
  att=g['muse_attention_decode']['loads'][ld]['rows']; m=g['muse_moe_w4a16']['loads'][ld]['rows'][0][3]
  dl=g['muse_decode_layer']['loads'][ld]['rows']
  out=[]
  for i,row in enumerate(dl):  # sliding, full
    out.append((row[1],row[2],row[3],b,att[i][3],m))  # weight, sg, ours, bf16, att, moe
  return out
C={ld:comp(ld) for ld in loads}
def pred(t):
  sp=[D[p].get(t,{}).get('speedup') for p in P[:3]]
  if None in sp: return None
  r=[ours[p]/s for p,s in zip(P[:3],sp)]
  logs=[]
  for ld in loads:
    sg=us=0
    for w,s,o,b,a,m in C[ld]:
      f=(b*r[0]+a*r[1]+m*r[2])/(b+a+m); sg+=w*s; us+=w*o*f
    logs.append(math.log(sg/us))
  return math.exp(sum(logs)/len(logs))
print('our share of decode step in components:',{ld:[round((b+a+m)/o,2) for w,s,o,b,a,m in C[ld]] for ld in loads})
rows=LB['muse_decode_layer']['rows'][:60]
res=[]
for r in rows:
  t=r['team'];p=pred(t)
  att=[D[q].get(t,{}).get('attempts') for q in P[:3]]
  if p: res.append((t,r['speedup'],round(p,4),round(r['speedup']/p-1,4),r['attempts'],att,[D[q][t]['speedup'] for q in P[:3]]))
for x in res: print(x)
