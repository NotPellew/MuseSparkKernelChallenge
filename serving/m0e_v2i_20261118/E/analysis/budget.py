"""Recompute first-turn arithmetic, traffic, observed host gaps and judge deltas."""
import csv
import json
from pathlib import Path
from statistics import median

packet = Path(__file__).resolve().parents[1]
root = packet.parents[2]
out = packet / "evidence"
ref = root / "serving/tools/tiny_muse_297e54fd/ref"
target = json.loads(next(ref.glob("meta*NVFP4_config.json")).read_text())["text_config"]
draft = json.loads(next(ref.glob("Radix*config.json")).read_text())
judges = {}
def write(filename, rows):
    with (out / filename).open("w") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

for arm, dirname in [("v2e","m0e_v2e_20261114"),("v2g-r1","m0e_v2g_20261116"),("B","m0e_v2i_20261118/B")]:
    path = next((root/"serving"/dirname).glob("scored_run*.json"))
    result = json.loads(path.read_bytes())["result"]
    log = path.with_suffix(".log").read_text()
    assert "startup log" in log and result["passed"] and result["gpus"] == 8
    if arm == "B":
        for rank in range(8):
            for marker in ("[fast-moe] 60 experts layers: 60 fast", "[row-shard]"):
                assert any(f"TP{rank} EP{rank}]" in line and marker in line for line in log.splitlines())
    judges[arm] = result
write("judge.csv", [dict(arm=k, **{x:r[x] for x in ("concurrency","ttft_first_p90_s","ttft_later_p90_s","acceptance","cache_hit","tok_s_per_user_e2e","spread")}, ratio=f["ratio"], node=j["node"], startup_s=j["startup_s"]) for k,j in judges.items() for r,f in zip(j["rungs"],j["frontier"]["points"],strict=True)])

rank=8
h=target["hidden_size"]; m=target["moe_hidden_size"]; ff=target["moe_intermediate_size"]
q=target["num_attention_heads"]*target["head_dim"]//rank
kv=target["num_key_value_heads"]*target["head_dim"]//rank
W=target["sliding_window"]; nf=target["layer_types"].count("full_attention"); ns=len(target["layer_types"])-nf
assert (nf,ns,q,kv,h,m,ff)==(16,46,1024,128,8192,4096,4096)
# PCIe/HBM and fabric are not interchangeable. Traffic below is one-directional.
ops=[]
def row(op,n,t,flops=0,byte=0,rate=989.5,link=False,note=""):
    ops.append(dict(op=op,prefix=n,rows=t,FLOP=flops,bytes=byte,rate_TF_s=rate if flops else "",floor_ms=max(flops/(rate*1e9),byte/(450e6 if link else 4.8e9)),basis=note))
T=judges["B"]["shape"]["first_turn"]
for n in range(0,T,16384):
    t=min(T-n,16384)
    full=t*(2*n+t+1)//2
    sliding=sum(min(i,W) for i in range(n+1,n+t+1))
    row("full QK+PV",n,t,4*q*full*nf,rate=1979,note="16 layers, optimistic FP8 MMA, excludes softmax. BF16-equivalent floor is twice this.")
    row("sliding QK+PV",n,t,4*q*sliding*ns,rate=1979,note="46 layers, 2048 keys including current")
    row("Q/K/V/O-gate projection",n,t,62*2*t*h*(2*q+2*kv))
    row("attention output projection",n,t,62*2*t*q*h)
    row("pooler + unpooler B",n,t,62*4*t*h*m//rank)
    row("router hi+lo",n,t,62*4*t*h*target["num_local_experts"],note="two BF16 matmuls, replicated; routing may overlap pooler")
    row("NVFP4 routed three projections",n,t,60*6*t*target["num_experts_per_tok"]*m*ff//rank,note="mean per rank, balanced ideal, excludes tile padding/dequant")
    row("boundary-layer routed three projections",n,t,2*6*t*target["num_experts_per_tok"]*m*ff//rank,note="layers 0 and 61 have no FP4 scales in weight index")
    for name,width,factor in [("attention TP all-reduce",h,2),("pooler all-gather",m,1),("expert reduce-scatter",m,1),("unpooler all-gather",h,1)]:
        row(name,n,t,byte=62*t*width*2*7//8*factor,link=True,note="ring-equivalent bytes sent; NVLS and inter-rank arrival differ")
    row("router input read",n,t,byte=62*t*h*2,note="one logical input pass; L2 reuse possible")
    row("BF16 boundary read+write",n,t,byte=62*4*t*h,note="per single dense-width pass; illustrative, do not sum with producers")
    row("draft feature FC",n,t,2*t*draft["hidden_size"]**2*len(draft["dflash_config"]["target_layer_ids"]),note="replicated target-hidden projection, if applied to every real row")
    row("draft context K+V",n,t,2*t*draft["hidden_size"]*(2*draft["head_dim"]*draft["num_key_value_heads"]//rank)*draft["num_hidden_layers"],note="5 local KV projections, excludes conv/norm and cache writes")
write("roofline.csv",ops)
h200=root/"h200/results/m0eb2_20261118_measure"
measure=[]
for side in ("A","B","C"):
    trials=[json.loads(p.read_bytes()) for p in sorted(h200.glob(f"b?-{side}.json"))]
    for cell in trials[0]["cells"]:
        # Scorer's paired comparison uses separate block medians. Preserve both.
        for i,b in enumerate(trials):
            c=b["cells"][cell]
            measure.append(dict(arm=side,block=i,cell=cell,rank_local_routes=sum(c["counts"]),graph_wall_us=median(x[0] for x in c["graph_us"]),graph_stream_us=median(x[1] for x in c["graph_us"])))
write("single-h200.csv",measure)
old=json.loads((packet.parent/"evidence/h200_ranges.json").read_bytes())
for n in [8192,16384]:
    vals=[r for r in old if r["arm"].startswith(f"G {n} U ")]
    print("v28 uniform",n,"wall, GPU-busy union, idle residual (us)",*[round(median(v[k] for v in vals),2) for k in ("wall_us","device_busy_us")],round(median(v["wall_us"]-v["device_busy_us"] for v in vals),2))
from collections import Counter
tot=Counter()
for o in ops: tot[o["op"]]+=o["floor_ms"]
print("whole turn per-rank category floors (ms; overlapping rows)",dict(tot))
for c in ("8192-R","16384-R","8192-U","16384-U"):
 print("clean B",c,median(r["graph_wall_us"] for r in measure if r["cell"]==c and r["arm"]=="B"))

# Logical read-once HBM scenarios. These are optimistic operand volumes, not
# measured HBM transactions. GEMM weights are reused within a chunk.
traffic=[]
def record(name,c,t,l,byte,f):
    compute=next(x['FLOP']/(x['rate_TF_s']*1e9) for x in ops if x['op']==name and x['prefix']==c)
    traffic.append(dict(op=name,prefix=c,rows=t,layers=l,logical_bytes=l*byte,
                        compute_floor_ms=compute,hbm_ms=l*byte/4.8e9,
                        max_floor_ms=max(compute,l*byte/4.8e9),assumptions=f))
for c in range(0,T,16384):
    t=min(T-c,16384)
    for name,l,keys in [('full QK+PV',nf,c+t),('sliding QK+PV',ns,min(c,W-1)+t)]:
        record(name,c,t,l,2*q*t*2+keys*2*kv,'read BF16 Q, write BF16 O, read FP8 K/V context once; excludes KV writes, conversions, softmax, tile reloads')
    for name,inp,oup in [('Q/K/V/O-gate projection',h,2*q+2*kv),('attention output projection',q,h)]:
        record(name,c,t,62,2*(inp*oup+t*(inp+oup)),'one BF16 matrix and activation input/output per layer')
    record('pooler + unpooler B',c,t,62,2*(2*h*m+2*((t+7)//8)*(h+m)),'row-sharded BF16 matmuls, full weights per rank; fabric accounted separately')
    record('router hi+lo',c,t,62,4*h*target['num_local_experts']+2*t*h+4*t*target['num_local_experts'],'2 BF16 weight matrices, one logical BF16 input and final FP32 output; intermediate writes excluded')
    fdim=draft['hidden_size']*len(draft['dflash_config']['target_layer_ids'])
    record('draft feature FC',c,t,1,2*(fdim*h+t*(fdim+h)),'replicated BF16 matrix and five concatenated features; gathers, hidden_norm and conv excluded')
write('logical_hbm.csv',traffic)
for routing in ('R','U'):
    proxy={}
    for side in ('A','B'):
        med=lambda c:median(r['graph_wall_us'] for r in measure if r['cell']==f'{c}-{routing}' and r['arm']==side)
        proxy[side]=60*(4*med(16384)+med(8192))/1e6
    print('one-rank extrapolation',routing,'A,B,saving,residual B (s)',proxy,proxy['A']-proxy['B'],judges['B']['rungs'][0]['ttft_first_p90_s']-proxy['B'])
print('c1 seconds per actual layer-call',6.522/(5*62),'per full-chunk-equivalent',6.522/(T/16384*62))
for o in ('full QK+PV','sliding QK+PV'):
    print(o,'TF per rank for each chunk',*[round(x['FLOP']/1e12,3) for x in ops if x['op']==o])
