"""Validate both physical traces and all clean requests, then rank exposed phases."""
import collections
import hashlib
import json
import math
import sqlite3
from pathlib import Path
from statistics import median
import sys

from arm import N,path_gate,shape_gate
from hardware import p4,platform
from setup import box,require

ORDER='warm-A warm-B b0-A b0-B b0-A2 trace-B trace-A b1-A2 b1-B b1-A'.split()
SLOW_BAND=.03
SEEDS=[6201,6202,6203]
BUCKETS={
    'attention':('attention_full','attention_swa'),
    'TP/EP communication':('pool_gather','unpool_gather','expert_scatter','tp_ar','expert_allreduce','other_collective'),
    'target dense projections':('qkv','out_proj','pool','unpool'),
    'experts':('experts',),
    'draft context':('draft_fc','draft_kv'),
    'router and norms':('router','norm'),
    'all GPUs idle':('idle',),
}

def inspect_phase(data,ttft):
    total=data['ms']
    require(math.isfinite(total) and total>0 and abs(ttft*1000-total)<max(10,ttft*10),'NVTX window disagrees with client')
    require(set(data['per_device'])=={str(i) for i in range(8)} and data['ops']>=8,'phase rank inventory')
    for spans in [data['exclusive_ms'],*data['per_device'].values()]:
        require(all(math.isfinite(t) and t>=0 for t in spans.values()) and abs(sum(spans.values())-total)<.01,'phase time coverage')
    return {k:sum(data['exclusive_ms'].get(p,0) for p in vals) for k,vals in BUCKETS.items()}

def check_raw(d,side,ph):
    with sqlite3.connect(f'{(d/"request.sqlite").resolve().as_uri()}?mode=ro&immutable=1',uri=True) as db:
        windows=db.execute("select start,end from NVTX_EVENTS left join StringIds on textId=id where coalesce(nullif(text,''),value)='E/first-token' and end is not null").fetchall()
        require(len(windows)==1 and list(windows[0])==ph['window'],'raw trace frame')
        lo,hi=windows[0]
        require(abs(ph['ms']-(hi-lo)/1e6)<1e-6,'raw trace duration')
        tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
        n=0
        for kind in ('KERNEL','MEMSET','MEMCPY'):
            table='CUPTI_ACTIVITY_KIND_'+kind
            if table in tables:
                n+=db.execute(f'select count(*) from {table} where end>? and start<?',(lo,hi)).fetchone()[0]
        require(n==ph['ops'],'raw activity count')
        marker='%grouped_projection%' if side=='B' else '%marlin%'
        ranks={r[0] for r in db.execute('select distinct deviceId from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on demangledName=id where end>? and start<? and lower(value) like ?',(lo,hi,marker))}
        require(ranks==set(range(8)),'raw eight-rank path')
        if side!='B':
            require(db.execute("select count(*) from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on demangledName=id where end>? and start<? and value like '%grouped_projection%'",(lo,hi)).fetchone()[0]==0,'B kernel in stock')

def evaluate(out):
    read=lambda p:json.loads(p.read_bytes())
    require((out/'order.txt').read_text().splitlines()==ORDER,'load order')
    clocks=platform(out)
    require(list(clocks)==list(map(int,(out/'clock.txt').read_text().split())),'expected clock')
    inventory=read(box/'weights.json')
    expected_bytes=sum(x['bytes'] for k in ('target','draft') for x in inventory[k].values())
    require((out/'verified-weights.txt').read_text().strip()==f'VERIFIED_BYTES {expected_bytes}','weights')
    installed=read(box/'installed.json')
    data={}
    phase={}
    prompts={int(k):v for k,v in read(box/'prompts.sha256.json').items()}
    paths={}
    for entry in ORDER:
        d=out/entry
        prefix,arm=entry.split('-')
        mode=prefix if prefix in ('trace','warm') else 'clean'
        identity='B' if arm=='B' else 'A'
        require(read(d/'sources.json')==installed[f"{identity}-{'trace' if mode=='trace' else 'clean'}"],'source manifest')
        log=(d/'server.log').read_bytes()
        path_gate(log.decode(errors='replace'),arm)
        side=read(d/'arm.json')
        require((side['arm'],side['mode'])==(arm,mode),'side mismatch')
        trials=[side['warm'],*side['trials']]
        seeds=[5300]+([] if mode=='warm' else [6201] if mode=='trace' else SEEDS)
        require([r['seed'] for r in trials]==seeds,'request inventory')
        prev=0
        for r in trials:
            s=r['seed']
            require((r['prompt'],r['completion'],r['cached'],r['prompt_sha256'])==(N,220,0,prompts[s]),'prompt/output/cache mismatch')
            require(1<=r['first_count']<=220 and 0<r['ttft_s']<=r['e2e_s'] and math.isfinite(r['e2e_s']),'invalid timing')
            a,b=r['log_span'];require(prev<=a<b<=len(log),'overlapping or invalid log window')
            prev=b
            chunks=shape_gate(log[a:b].decode(errors='replace'),arm)
            require([list(c) for c in chunks]==r['chunks'],'reported path and logs differ')
            schedule=tuple(v for _,v in chunks)
            require(paths.setdefault(identity,schedule)==schedule,'trace, warm or clean graph policy differs')
            if s!=5300: p4(d/f'p4-{s}.csv',clocks)
        data[entry]={r['seed']:r['ttft_s'] for r in side['trials']}
        if mode=='trace':
            ph=read(d/'phase.json')
            check_raw(d,arm,ph)
            phase[arm]=dict(exclusive_ms=inspect_phase(ph,trials[1]['ttft_s']),ms=ph['ms'])
    # Pair by prompt and block. Report A/A independently even when B is faster.
    aa=[];ba=[];clean={}
    for arm in ('A','A2','B'):
        clean[arm]=[median(data[f'b{b}-{arm}'].values()) for b in (0,1)]
    for b in (0,1):
        aa.append(median(data[f'b{b}-A2'][s]/data[f'b{b}-A'][s] for s in SEEDS))
        ba.append(median(data[f'b{b}-A'][s]/data[f'b{b}-B'][s] for s in SEEDS))
    issues=[]
    if any(abs(x-1)>SLOW_BAND for x in aa):issues.append('stock/stock outside 3%')
    overhead={}
    for arm in ('A','B'):
        reference=median(data[f'b{b}-{arm}'][6201] for b in (0,1))
        overhead[arm]=data[f'trace-{arm}'][6201]/reference
        if not .75<=overhead[arm]<=1.35:issues.append(f'{arm} trace/clean outside 0.75..1.35')
        ph=phase[arm]
        if sum(ph['exclusive_ms'].values())<.75*ph['ms']:issues.append(f'{arm} overlap/unclassified above 25%')
    measured=phase['B']['exclusive_ms']
    ranked=sorted(measured,key=measured.get,reverse=True)
    best=ranked[0]
    if measured[best]<max(300,.15*phase['B']['ms']):issues.append('no large exposed phase')
    if measured[best]-measured[ranked[1]]<.03*phase['B']['ms']:issues.append('top two phases within 3% of wall')
    return dict(verdict='INCONCLUSIVE' if issues else 'PROFILE_READY',issues=issues,
                next_investigation=None if issues else best,clean_seconds=clean,AA_ratio=aa,stock_over_B=ba,
                trace_over_clean=overhead,phase=phase,
                exclusive_ms_delta_B_minus_stock={k:measured[k]-phase['A']['exclusive_ms'][k] for k in BUCKETS})

if __name__=='__main__':
    out=Path(sys.argv[1])
    result=evaluate(out)
    (out/'decision.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
