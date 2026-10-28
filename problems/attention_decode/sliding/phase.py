#!/usr/bin/env python3
"""Cold-L2 graph phase probe. Diagnostic instrumentation is explicitly intrusive.
Globaltimer(ns) supports CTA-start skew; clock64 differences are same-CTA only.
No phase is assumed to equal the uninstrumented event-time contribution.
"""
import argparse
import hashlib
import json
import statistics as st
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT/'h200'), str(HERE.parent)]
import torch
import harness_ad as H
import reference
import replica_core as rc

PAIRS = {
    'entry_to_segment': (0,16),
    'page_and_raw_issue': (16,17),
    'page_wait_barrier': (17,1),
    'initial_kv_issue': (1,8),
    'raw_q_residual_wait': (8,18),
    'rope_table': (18,9),
    'q_norm_rope_pack': (9,10),
    'new_kv_norm_store': (10,11),
    'new_kv_patch': (11,2),
    'consumer_setup': (2,19),
    'first_kv_residual_wait': (19,12),
    'first_tile_compute': (12,13),
    'remaining_tiles_and_drain': (13,3),
    'partial_reduction_issue': (3,20),
    'partial_publication_barrier': (20,21),
    'request_wait_or_last_detection': (21,4),
    'finalize_output_reset': (4,5),
    'final_cta_sync': (5,22),
}

def med(xs):
    return st.median(xs) if xs else None

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--reps',type=int,default=25)
    ap.add_argument('--out',default=str(HERE/'results/phase.json'))
    args=ap.parse_args()
    base=H.load_module(str(HERE/'cand_base.py'))
    lab=H.load_module(str(HERE/'cand_phase.py'))
    timer=rc.Timer(flush_mb=512,gate_us=300)
    overhead=timer.overhead(reps=20)['overhead_ns']
    rows=[]
    for shape in H.SCORED[::2]:
        data=reference.generate_input(seed=4242,**H.parse(shape))
        cfg=data['config']; B,L=cfg['batch'],cfg['q_len']; pairs=cfg['num_kv_heads']//2
        plan=base._plan(B,pairs,L,cfg['window'],data['page_table'].shape[1],cfg['page_size'],data['qkv'].device)
        plan.update(base._TUNED.get((B,L,True,pairs),{}))
        n=plan['n_splits']*B*pairs
        dbg=torch.zeros((max(n,1024),128),device='cuda',dtype=torch.int64)
        ga,oa=rc.capture(lambda: base.kernel_fn(data))
        # Separate build and input allocation, same seed. Phase uses its own workspace.
        gd,od=rc.capture(lambda: lab._launch(data,dbg=dbg))
        ta=[]; td=[]; samples=[]; skew=[]; span=[]; clocks=[]
        for rep in range(args.reps):
            dbg.zero_()
            if rep%2:
                td.append(timer.time_graph(gd)-overhead);ta.append(timer.time_graph(ga)-overhead)
            else:
                ta.append(timer.time_graph(ga)-overhead);td.append(timer.time_graph(gd)-overhead)
            d=dbg[:n].cpu().tolist()
            active=[x for x in d if x[16]>0 and x[22]>0]
            starts=[x[0] for x in active]
            ends=[x[22] for x in active]
            skew.append((max(starts)-min(starts))/1000)
            span.append((max(ends)-min(starts))/1000)
            ps={}
            for name,(a,b) in PAIRS.items():
                vals=[(x[b]-x[a])/1000 for x in active if x[a]>0 and x[b]>=x[a]]
                cy=[x[64+b]-x[64+a] for x in active if x[64+a]>0 and x[64+b]>=x[64+a]]
                ps[name]={'cta_median_us':med(vals),'cta_p95_us':sorted(vals)[int(.95*(len(vals)-1))] if vals else None,'cycles_median':med(cy),'count':len(vals)}
            # The last-finishing CTA gives a serial device critical-path breakdown for this replay.
            critical=max(active,key=lambda x:x[22])
            ps['critical_path_us']={name:(critical[b]-critical[a])/1000 if critical[a]>0 and critical[b]>=critical[a] else None for name,(a,b) in PAIRS.items()}
            clocks.append(critical)
            samples.append(ps)
        gd.replay();torch.cuda.synchronize()
        ok,msg=reference.check_implementation(data,reference.collect(data,od))
        if not ok: raise RuntimeError(msg)
        phases={name:{key:med([s[name][key] for s in samples if s[name][key] is not None]) for key in ('cta_median_us','cta_p95_us','cycles_median','count')} for name in PAIRS}
        critical={name:med([s['critical_path_us'][name] for s in samples if s['critical_path_us'][name] is not None]) for name in PAIRS}
        row=dict(shape=shape,plan=plan,net_base_us=med(ta)/1000,net_instrumented_us=med(td)/1000,instrumentation_effect_us=(med(td)-med(ta))/1000,
                 cta_start_skew_us=med(skew),device_span_us=med(span),phases=phases,critical_path_us=critical,raw_samples=samples,critical_stamps=clocks,reference_ok=ok)
        print('PHASE',json.dumps({k:v for k,v in row.items() if k not in ('raw_samples','critical_stamps')}),flush=True)
        rows.append(row)
        del ga,gd,oa,od,data,dbg
        torch.cuda.empty_cache()
    doc=dict(status='MEASURED diagnostic, instrumentation perturbs schedule',gpu=rc.gpu_env(),overhead_us=overhead/1000,
             phase_md5=hashlib.md5((HERE/'cand_phase.py').read_bytes()).hexdigest(),shapes=rows)
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    Path(args.out).write_text(json.dumps(doc,indent=1))

if __name__=='__main__':main()
