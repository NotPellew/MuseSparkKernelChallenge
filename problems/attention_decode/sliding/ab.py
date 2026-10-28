#!/usr/bin/env python3
"""Independent-process A/B + separately compiled A/A, cold-L2 + spin-gated graphs.
Uses team abstat; ratio B/A. No judge calls. Also emits six load-sum ratios.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import statistics as st
import subprocess
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'h200'),str(ROOT/'dev/tools'),str(HERE.parent)]

NEARBY=[
    'batch 4, ctx 80000, heads tp8, layer sliding, page 1, dist soft',
    'batch 4, ctx 80000, heads tp8, layer sliding, page 1, q_len 8, dist soft',
    'batch 7, ctx 6000, heads tp8, layer sliding, page 1, dist soft',
    'batch 1, ctx 4096, heads tp8, layer sliding, page 64, q_len 8, dist edges',
    'batch 1, ctx 110000, heads tp8, layer sliding, page 1, dist soft',

    'batch 8, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft',
    'batch 24, ctx 60000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft',
    'batch 48, ctx 40000, heads tp8, layer sliding, page 1, spread agentic, dist soft',
    'batch 7, ctx 2100, heads tp8, layer sliding, page 1, q_len 8, dist edges',
    'batch 16, ctx 80000, heads tp8, layer sliding, page 16, spread agentic, q_len 8, dist soft',
    'batch 1, ctx 2041, heads tp8, layer sliding, q_len 8, page 1, dist edges',
    'batch 3, ctx 4000, heads dp, layer sliding, page 64, q_len 8, dist soft, kv_scale 0.015625',
]

def block(args):
    import torch
    import harness_ad as H
    import reference
    import replica_core as rc
    path_a=Path(args.base_file).resolve()
    path_b=Path(args.file).resolve()
    if args.mode=='aa':
        s=path_a.read_text()
        s,n=re.subn(r'okc_attn_sl_\w+\{tag\}', 'okc_attn_sl_aa_'+path_a.stem+'{tag}',s)
        assert n==1
        path_b=HERE/'results'/('aa_'+path_a.name)
        path_b.parent.mkdir(parents=True,exist_ok=True)
        path_b.write_text(s)
    mods={}
    paths={'A':path_a,'B':path_b}
    order=['B','A'] if args.index%2 else ['A','B']
    for side in order: mods[side]=H.load_module(str(paths[side]))
    timer=rc.Timer(flush_mb=512,gate_us=300)
    overhead=timer.overhead(reps=20)['overhead_ns']
    shapes=H.SCORED + (NEARBY if args.nearby else [])
    if args.sliding_only: shapes=[s for s in shapes if 'sliding' in s]
    result={}
    for shape in shapes:
        data={}; graphs={}; outs={}
        for side in order:
            # Identical fresh values and metadata; independent allocation of mutable KV caches.
            data[side]=reference.generate_input(seed=4242+args.index*17,**H.parse(shape))
            graphs[side],outs[side]=rc.capture(lambda side=side:mods[side].kernel_fn(data[side]))
            graphs[side].replay();torch.cuda.synchronize()
            ok,msg=reference.check_implementation(data[side],reference.collect(data[side],outs[side]))
            print(f'AB_CHECK {side} {shape} {ok} {msg[:120]}',flush=True)
            if not ok: raise RuntimeError(msg)
        times={'A':[],'B':[]}
        for rep in range(args.reps):
            for side in (order if rep%2==0 else order[::-1]):
                t=timer.time_graph(graphs[side])-overhead
                if t<=0: raise RuntimeError('nonpositive net time; invalid timer calibration')
                times[side].append(t/1000)
        result[shape]=times
        print(f'AB_SHAPE {shape} B/A={st.median([b/a for a,b in zip(times["A"],times["B"]) ]):.5f}',flush=True)
        del data,graphs,outs
        torch.cuda.synchronize();torch.cuda.empty_cache()
    print('AB_JSON '+json.dumps(result),flush=True)

def run(args):
    from abstat import analyse,report
    if args.blocks<5: raise SystemExit('need >=5 independent blocks')
    outdir=Path(args.outdir);outdir.mkdir(parents=True,exist_ok=True)
    def hashes():
        return dict(base_md5=hashlib.md5(Path(args.base_file).read_bytes()).hexdigest(),
                    candidate_md5=hashlib.md5(Path(args.file).read_bytes()).hexdigest())
    source_hashes=hashes()
    # A failed retry must not leave an earlier successful verdict eligible for gates.
    for name in ('verdict.json','load_verdict.json','ab.json','loads.json','partial.json'):
        (outdir/name).unlink(missing_ok=True)
    ab=[];aa=[]
    for i in range(args.blocks):
        # Both modes are fresh processes, interleaved by block; alternate starting mode too.
        for mode in (['aa','ab'] if i%2 else ['ab','aa']):
            cmd=[sys.executable,'-u',str(Path(__file__)), 'block',args.file,'--base-file',args.base_file,'--mode',mode,'--index',str(i),'--reps',str(args.reps)]
            if args.nearby:cmd+=['--nearby']
            if args.sliding_only:cmd+=['--sliding-only']
            p=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            got=[]
            with (outdir/f'{mode}_{i}.log').open('w') as f:
                for line in p.stdout:
                    f.write(line);f.flush();print(line,end='',flush=True)
                    if line.startswith('AB_JSON '):got.append(json.loads(line[8:]))
            if p.wait()!=0 or len(got)!=1:raise RuntimeError(f'block {mode} {i} failed; see log')
            (ab if mode=='ab' else aa).append(got[0])
            # Persist partial progress without giving it a verdict.
            (outdir/'partial.json').write_text(json.dumps({'blocks':ab,'aa':{'blocks':aa}}))
    if hashes()!=source_hashes:raise RuntimeError('source changed during A/B; no valid verdict')
    doc={'blocks':ab,'aa':{'blocks':aa},'meta':dict(**source_hashes,reps=args.reps,gate_us=300,flush_mb=512)}
    (outdir/'ab.json').write_text(json.dumps(doc,indent=1))
    res=analyse(doc);(outdir/'verdict.json').write_text(json.dumps(res,indent=1));print(report(res),flush=True)
    # Judge score is a geometric mean of load-time sums, not of per-shape speedups.
    def loads(blocks):
        ret=[]
        for block in blocks:
            ls={}
            for B in (1,16,32):
                for L in (1,8):
                    matches=[(s,t) for s,t in block.items() if s.startswith(f'batch {B}, ctx 80000,') and ('q_len 8' in s)==(L==8)]
                    if len(matches)!=2:continue
                    ts={side:[sum((46 if 'sliding' in s else 16)*t[side][i] for s,t in matches) for i in range(args.reps)] for side in ('A','B')}
                    ls[f'b{B}_q{L}_load']=ts
            ret.append(ls)
        return ret
    if not args.sliding_only:
        load_doc={'blocks':loads(ab),'aa':{'blocks':loads(aa)}}
        (outdir/'loads.json').write_text(json.dumps(load_doc,indent=1))
        lr=analyse(load_doc);(outdir/'load_verdict.json').write_text(json.dumps(lr,indent=1));print('LOAD_SUMS\n'+report(lr),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['run','block']);ap.add_argument('file')
    ap.add_argument('--base-file',default=str(HERE/'cand_base.py'))
    ap.add_argument('--blocks',type=int,default=5);ap.add_argument('--reps',type=int,default=32);ap.add_argument('--outdir',default=str(HERE/'results/ab'))
    ap.add_argument('--index',type=int,default=0);ap.add_argument('--mode',choices=['ab','aa'],default='ab');ap.add_argument('--nearby',action='store_true');ap.add_argument('--sliding-only',action='store_true')
    a=ap.parse_args();(run if a.command=='run' else block)(a)
