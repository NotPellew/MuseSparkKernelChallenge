#!/usr/bin/env python3
"""Reference gates and >=2000 graph replays with changing QKV every replay.
Four independently generated QKV states share immutable history and metadata.
Each state is checked against reference before and after the soak; every replay
is compared with that state's reference-approved baseline output and new KV.
This is correctness-only; no timing claims. --short for sanitizers.
"""
import argparse
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE)]
import torch
import harness_ad as H
import reference
from ab import NEARBY

def checked(mod,data,label):
    out=mod.kernel_fn(data);torch.cuda.synchronize()
    ok,msg=reference.check_implementation(data,reference.collect(data,out))
    print('REF',label,ok,msg[:160],flush=True)
    if not ok:raise RuntimeError(msg)
    return out

def soak(mod,base,shape,reps):
    data=reference.generate_input(seed=7301,**H.parse(shape))
    gen=torch.Generator(device='cuda').manual_seed(1849)
    states=[data['qkv'].clone()]
    for _ in range(3):states.append(torch.randn(data['qkv'].shape,device='cuda',generator=gen,dtype=torch.float32).to(torch.bfloat16))
    wants=[]; want_k=[];want_v=[]
    for i,qkv in enumerate(states):
        data['qkv'].copy_(qkv)
        out=checked(base,data,f'baseline state{i} {shape}')
        wants.append(out.clone())
        # FP8 conversion to float is exact; index_select on bytes works on older PyTorch too.
        loc=data['cache_loc'].long()
        want_k.append(data['k_cache'].view(torch.uint8).reshape(-1,data['config']['num_kv_heads']*64).index_select(0,loc).clone())
        want_v.append(data['v_cache'].view(torch.uint8).reshape(-1,data['config']['num_kv_heads']*64).index_select(0,loc).clone())
    # Warm on a side stream before capture.
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):mod.kernel_fn(data)
    torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=mod.kernel_fn(data)
    loc=data['cache_loc'].long();cols=data['config']['num_kv_heads']*64
    failures=torch.zeros((),device='cuda',dtype=torch.int32)
    maxerr=torch.zeros((),device='cuda',dtype=torch.float32)
    for i in range(reps):
        k=i%4;data['qkv'].copy_(states[k]);graph.replay()
        f=out.float();w=wants[k].float()
        # Match every row, including near-zero rows; fail any NaN/Inf or >0.3% L2 drift.
        den=w.square().mean(-1).sqrt().clamp_min(1e-6)
        err=(f-w).square().mean(-1).sqrt()/den
        bad=(~torch.isfinite(f)).any() | (err>0.003).any()
        gotk=data['k_cache'].view(torch.uint8).reshape(-1,cols).index_select(0,loc)
        gotv=data['v_cache'].view(torch.uint8).reshape(-1,cols).index_select(0,loc)
        bad=bad | (gotk!=want_k[k]).any() | (gotv!=want_v[k]).any()
        # Publication flags must be clean on EVERY ordered replay, not just after
        # the final state. This lab-only read is outside the candidate/timing path.
        if hasattr(mod,'_WS'):
            bad=bad | (mod._WS[str(data['qkv'].device)][2][4096:8192]!=0).any()
        failures.add_(bad.to(torch.int32));maxerr.copy_(torch.maximum(maxerr,err.max()))
        if (i+1)%100==0:torch.cuda.synchronize()
    torch.cuda.synchronize()
    n=int(failures.item());peak=float(maxerr.item())
    print('SOAK',shape,'changing_qkv_replays',reps,'failures',n,'max_row_relative_l2',peak,flush=True)
    if n:raise RuntimeError('soak mismatch')
    for i,qkv in enumerate(states):
        data['qkv'].copy_(qkv);graph.replay();torch.cuda.synchronize()
        ok,msg=reference.check_implementation(data,reference.collect(data,out))
        print('SOAK_FINAL_REF',i,ok,flush=True)
        if not ok:raise RuntimeError(msg)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('file');ap.add_argument('--mode',choices=['reference','soak','san'],default='reference');ap.add_argument('--reps',type=int,default=2000)
    a=ap.parse_args();mod=H.load_module(a.file)
    if a.mode=='soak':
        if a.reps<2000:raise SystemExit('need >=2000')
        base=H.load_module(str(HERE/'cand_base.py'))
        for shape in H.SCORED[::2]:soak(mod,base,shape,a.reps)
    else:
        if a.mode=='san':
            shapes=[f'batch {b}, ctx 2100, heads tp8, layer sliding, page {p}, q_len {l}, dist edges' for b,l,p in [(1,1,1),(4,1,1),(16,1,1),(32,1,1),(1,8,1),(4,8,1),(16,8,1),(32,8,1),(3,8,64)]]
        else:shapes=H.TESTS+H.SCORED+NEARBY
        for i,shape in enumerate(shapes):
            data=reference.generate_input(seed=8100+i,**H.parse(shape));out=checked(mod,data,shape)
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):mod.kernel_fn(data)
            torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):out=mod.kernel_fn(data)
            for _ in range(5):g.replay()
            torch.cuda.synchronize();ok,msg=reference.check_implementation(data,reference.collect(data,out))
            if not ok:raise RuntimeError(msg)
            print('GRAPH_REF',shape,ok,flush=True)
            del g,data,out;torch.cuda.empty_cache()
        # Explicit speculative-length miss: metadata shape is longer than the
        # actual request. Trailing empty splits must neither signal nor be waited
        # for. All real page entries are unchanged; padded entries are not used.
        for l in (1,8):
            shape=f'batch 1, ctx 31, heads tp8, layer sliding, page 1, q_len {l}, dist edges'
            data=reference.generate_input(seed=9190+l,**H.parse(shape))
            pt=data['page_table']
            data['page_table']=torch.cat([pt,pt[:,-1:].expand(-1,256)],dim=1).contiguous()
            checked(mod,data,f'SPEC_MISS_EMPTY {shape}')
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):out=mod.kernel_fn(data)
            for _ in range(5):g.replay()
            torch.cuda.synchronize()
            ok,msg=reference.check_implementation(data,reference.collect(data,out))
            if not ok:raise RuntimeError(msg)
            if hasattr(mod,'_WS') and torch.count_nonzero(mod._WS[str(data['qkv'].device)][2][4096:8192]).item():
                raise RuntimeError('ready flags not reset after speculative fallback')
            print('SPEC_MISS_EMPTY_GRAPH_REF',l,ok,flush=True)
    print('GATE_ALL_OK',a.mode,flush=True)
