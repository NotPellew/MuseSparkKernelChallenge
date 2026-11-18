"""Compute per-load sensitivity and paired local timing from the retained measurements."""
import csv
import json
import math
from pathlib import Path
import statistics

packet = Path(__file__).resolve().parents[1]
ev = packet / 'evidence'
source = next((packet.parent / 'm0e_v2g_20261116').glob('scored_run_711ba70c*.json'))
r1 = json.loads(source.read_bytes())['result']
raw = json.loads((ev/'final_plan.json').read_bytes())['wall_us']
timing = []
for m, samples in raw.items():
    med = statistics.median
    timing.append(dict(rows=int(m),n=len(samples),r1=med(s['r1'] for s in samples),
                       v2i=med(s['v2i'] for s in samples),aa=med(s['aa'] for s in samples),
                       paired_saved_us=med(s['r1']-s['v2i'] for s in samples),
                       faster=sum(s['v2i']<s['r1'] for s in samples)))
def write(name, data):
    with (ev/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys())
        w.writeheader()
        for r in data: w.writerow({k:round(v,5) if isinstance(v,float) else v for k,v in r.items()})
write('local_summary.csv',timing)
shape=r1['shape']
turns=shape['turns']; y=shape['output_mean']
tokens=turns*(shape['first_turn']+y)+(shape['new_per_turn']+y)*turns*(turns-1)//2
# A sensitivity, not a fitted frontier. Only the first prompt is counted.
chunk_equivalents = shape['first_turn']/16384
delta_s=timing[-1]['paired_saved_us']*1e-6*60*chunk_equivalents
rungs=[]
for r,p in zip(r1['rungs'],r1['frontier']['points'],strict=True):
    assert r['concurrency']==p['concurrency']
    wall=tokens/(8*r['tok_s_per_gpu'])
    gain=wall/(wall-delta_s)
    rungs.append(dict(users=r['concurrency'],baseline_scored=p['ratio'],slot_wall_s=wall,
                      assumed_saved_s=delta_s,throughput_gain_percent=(gain-1)*100,
                      constant_frontier_shape_scenario=p['ratio']*gain))
# Reinterpolate both model curves at the recorded stock per-user speed.
# Rescale the measured ratios by this incremental change because only the
# published rung means are available, whereas the judge pairs individual reps.
def throughput_at(rows, user_speed):
    rows=sorted(rows)
    if user_speed <= rows[0][0]:
        return rows[0][1]
    if user_speed >= rows[-1][0]:
        return rows[-1][1]
    for (x0,y0),(x1,y1) in zip(rows,rows[1:]):
        if x0 <= user_speed <= x1:
            fraction=math.log(user_speed/x0)/math.log(x1/x0)
            return y0*(y1/y0)**fraction
    raise ValueError(user_speed)
base_curve=[(r['tok_s_per_user_e2e'],r['tok_s_per_gpu']) for r in r1['rungs']]
gains=[1+r['throughput_gain_percent']/100 for r in rungs]
new_curve=[(x*g,y*g) for (x,y),g in zip(base_curve,gains,strict=True)]
for row,point in zip(rungs,r1['frontier']['points'],strict=True):
    x=point['tok_s_per_user']
    inc=throughput_at(new_curve,x)/throughput_at(base_curve,x)
    row['frontier_ratio_scenario']=row['baseline_scored']*inc
write('load_sensitivity.csv',rungs)
print('reinterpolated sensitivity',statistics.geometric_mean(r['frontier_ratio_scenario'] for r in rungs))
