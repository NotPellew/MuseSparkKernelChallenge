"""Replay the v28 saved fixture generator, with a hash check against the original H200 inputs."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import torch

b=Path(__file__).resolve().parents[1]
repo=b.parents[2]
sys.path.insert(0,str(repo/'serving/m0e_20261116_v28/box'))
import v2e_probe as v
raw=repo/'h200/results/m0e_20261116T090449Z/raw_results/50_v2e/time_b1/run/stage_time.json'
ref=json.loads(raw.read_bytes())
inputs=json.loads((raw.parents[2]/'stock/run/stage_stock.json').read_bytes())['inputs']
def split_units(jobs, units, cs, unit_cost, grid):
    # Every job is a full 64 rows in A's padded launches. Reconstruct the
    # integer work intervals wgs_range assigns to the 132 CTAs.
    cu=16*cs+unit_cost
    bounds=[]
    for c in range(grid):
        x=jobs*units*cu*c//grid
        u,rem=divmod(x,cu)
        st=max(0,(rem-unit_cost)//cs)
        bounds.append(u*16+st)
    return len({bd//16 for bd in bounds if bd%16})
with (b/'experiments/full_k/evidence/stripes.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow('set,tokens,input_md5,A_padded_rows,B_padded_rows,A_fused_launches,B_grouped_calls,A_split_units,B_split_units,B_extra_padded_floor_ms'.split(','))
    for t in (8192,16384):
        for rs,gen in (('U',lambda:v.route_U(t)),('S',lambda:v.route_S(t,0))):
            ids,_=gen()
            rec=ref['cells'][f'L59.r0|{rs}|{t}']
            md5=hashlib.md5(ids.numpy().tobytes()).hexdigest()
            assert md5 == inputs[f'ids_L59.r0_{t}_{rs}']
            hist=ids.flatten().bincount(minlength=256)[:32]
            assert hist.tolist()==rec['counts']
            jobs=lambda counts: int(((counts+63)//64).sum())
            a=jobs(hist)
            stripe_counts=[x.flatten().bincount(minlength=256)[:32] for x in ids.split(4096)]
            bs=sum(jobs(c) for c in stripe_counts)
            chunks=[min(6,a-j) for j in range(0,a,6)]
            splits=sum(split_units(n,32,207,80,132)+split_units(n,16,174,70,132) for n in chunks)
            w.writerow([rs,t,md5,a*64,bs*64,len(chunks),len(stripe_counts),splits,0,(bs-a)*64*6*4096**2/989e9])
