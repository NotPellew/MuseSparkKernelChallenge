"""Estimate the effect of changing the router all-gather. All rates/exposures are assumptions."""
import csv
import json
import math
from pathlib import Path
from statistics import geometric_mean

p = Path(__file__).resolve().parents[1]
e = json.loads(next((p.parent/"E").glob("scored_run*.json")).read_text())["result"]
cfg = json.loads(next((p.parents[1]/"tools/tiny_muse_297e54fd/ref").glob("meta*NVFP4_config.json")).read_text())["text_config"]
t, n, h, experts, tp = e["shape"]["first_turn"], cfg["num_hidden_layers"], cfg["hidden_size"], cfg["num_local_experts"], e["gpus"]
assert (t,n,h,experts,tp) == (74160,62,8192,256,8)

def write(name, rows):
    with (p/"evidence"/name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

chunks = []
for start in range(0,t,16384):
    rows = min(t-start,16384)
    local = (rows+tp-1)//tp
    old = (tp-1)*local*h*2*n
    new = (tp-1)*local*experts*4*n
    chunks.append(dict(chunk=len(chunks)+1,rows=rows,local_rows=local,layers=n,
                       F_send_bytes=old,G_send_bytes=new,send_saved=old-new,
                       G_fill_write_bytes=rows*h*2, G_owned_copy_read_write=local*h*4*n,
                       split2_FLOPs_per_rank_both_arms=4*rows*h*experts*n))
write("roofline.csv",chunks)
send = sum(c["send_saved"] for c in chunks)
pad = sum(c["G_fill_write_bytes"] + c["G_owned_copy_read_write"] for c in chunks)

def at(curve, target):
    curve=sorted(curve)
    if target<=curve[0][0]:
        return curve[0][1]
    for (x0,y0),(x1,y1) in zip(curve,curve[1:]):
        if target<=x1:
            return y0*(y1/y0)**(math.log(target/x0)/math.log(x1/x0))
    return curve[-1][1]

rungs=e["rungs"]
curve=[(r["tok_s_per_user_e2e"],r["tok_s_per_gpu"]) for r in rungs]
f_cases=list(csv.DictReader((p.parent/"F/evidence/sensitivity.csv").open()))
base=geometric_mean(q["ratio"] for q in e["frontier"]["points"])
def project(delta, parent):
    new = []
    for r,(x,y) in zip(rungs,curve,strict=True):
        # Per-user 13-turn service window, following E/F's public-rule interpolator.
        # One fully charged uncached prompt for each active user. Later turns excluded.
        slot=e["shape"]["turns"]*e["shape"]["output_mean"]/x
        gain=slot/(slot-r["concurrency"]*delta)
        new.append((gain*x,gain*y))
    out=[]
    for r,q in zip(rungs,e["frontier"]["points"],strict=True):
        users=r["concurrency"]
        f=next(c for c in f_cases if c["scenario"]==parent and int(c["users"])==users)
        # Parent improvement is a scenario itself, independently varied.
        ratio=float(f["F_ratio_scenario"])*at(new,q["tok_s_per_user"])/at(curve,q["tok_s_per_user"])
        out.append(dict(users=users,first_wall_saved_s_model=users*delta,rank_ratio=ratio,
                        frontier_vs_E_pct=100*(ratio/q["ratio"]-1)))
    return out

modeled=[]
for name, bw, exposed, mem, route_us, parent in (
    ("adverse",450,.20,2.0,40,"no_exposure"),
    ("fast_fabric",450,.80,3.0,30,"partial"),
    ("middle",300,.90,3.0,25,"partial"),
    ("fully_exposed_same_rate",300,1.,3.0,25,"partial"),
    ("busy_fabric",200,.95,3.0,25,"partial"),
    ("slow_fabric",150,1.0,3.0,25,"partial")):
    # Same pair of GEMMs each way. Charge the full fill/copy byte count,
    # and explicitly charge an exposed route/join cost per layer and chunk.
    # No added credit for extra overlap or saving input-copy traffic inside NCCL.
    delta=send/bw/1e9*exposed-pad/mem/1e12-len(chunks)*n*route_us/1e6
    values=project(delta,parent)
    score=geometric_mean(v["rank_ratio"] for v in values)
    for v in values:
        modeled.append(dict(scenario=name,send_GBs=bw,exposed=exposed,extra_HBM_TBs=mem,
                            route_join_us_per_call=route_us,parent_scenario=parent,
                            router_seconds_saved_per_prompt=delta,score=score,
                            score_vs_E_pct=(score/base-1)*100,**v))
write("sensitivity.csv",modeled)

lo, hi = 0., 1.
for _ in range(50):
    mid=(lo+hi)/2
    if geometric_mean(v["rank_ratio"] for v in project(mid,"partial")) < 1.03*base:
        lo=mid
    else:
        hi=mid
print("first-turn router saving needed for +3% vs E, partial F scenario",round(hi,6),"seconds")
print("middle assumptions maximum send GB/s for +3%",round(.9*send/(hi+pad/3e12+len(chunks)*n*25e-6)/1e9,2))
print("send saved",send,"extra local bytes",pad,"split2 FLOPs",sum(c["split2_FLOPs_per_rank_both_arms"] for c in chunks))
for x in modeled[::4]:
    print(x["scenario"],round(x["router_seconds_saved_per_prompt"],4),round(x["score"],5),round(x["score_vs_E_pct"],2))
