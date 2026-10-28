#!/usr/bin/env python3
"""Single-process screen after phase0. Not an A/B adoption verdict."""
import json
import sys
from pathlib import Path
import statistics as st
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[2]/'h200')]
import torch
import harness_ad as H
import reference
import replica_core as rc

def main():
    names=sys.argv[1:] or ['base','ring4','ring6','ready']
    mods={n:H.load_module(str(HERE/f'cand_{n}.py')) for n in names}
    timer=rc.Timer(flush_mb=512,gate_us=300);ov=timer.overhead(reps=20)['overhead_ns']
    rows=[]
    for shape in H.SCORED[::2]:
        graphs={};inputs={};outs={}
        for n,m in mods.items():
            data=reference.generate_input(seed=4242,**H.parse(shape));inputs[n]=data
            graphs[n],outs[n]=rc.capture(lambda m=m,data=data:m.kernel_fn(data))
            graphs[n].replay();torch.cuda.synchronize()
            ok,msg=reference.check_implementation(data,reference.collect(data,outs[n]));print('SCREEN_REF',n,shape,ok,msg[:100],flush=True)
            if not ok:raise RuntimeError(msg)
        times={n:[] for n in names}
        for i in range(32):
            order=names[i%len(names):]+names[:i%len(names)]
            for n in order:times[n].append((timer.time_graph(graphs[n])-ov)/1000)
        row={'shape':shape,'times':times,'medians':{n:st.median(ts) for n,ts in times.items()}}
        print('SCREEN',json.dumps(row['medians']),shape,flush=True);rows.append(row)
        del inputs,graphs,outs;torch.cuda.empty_cache()
    out=HERE/'results/screen.json';out.parent.mkdir(exist_ok=True);out.write_text(json.dumps({'status':'MEASURED SCREEN ONLY: one process, no A/A, no adoption verdict','rows':rows},indent=1))
if __name__=='__main__':main()
