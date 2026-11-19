"""Exercise prepare_for_decode with real streams, actual slot assignment and a fixed inventory of free slots."""
import argparse
import contextlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from statistics import median
import time

import torch
from sglang.srt.speculative import dflash_info_v2 as orig
assert Path(orig.__file__).read_bytes() == Path("/pinned.py").read_bytes()
from sglang.srt.mem_cache import allocation

def load_candidate(path):
    s = importlib.util.spec_from_file_location("experimental_dflash_info",path)
    mod=importlib.util.module_from_spec(s)
    sys.modules[s.name]=mod
    s.loader.exec_module(mod)
    return mod

p=argparse.ArgumentParser()
p.add_argument("other",type=Path)
p.add_argument("out",type=Path)
args=p.parse_args()
other=load_candidate(args.other)
orig.get_spec=other.get_spec=lambda: NS(speculative_num_draft_tokens=8)
dev=torch.device("cuda",0)
s=torch.cuda.Stream()
slots=torch.arange(8192,dtype=torch.int64,device=dev)+7000
def allocate(tree,n):
    tree.called.append(n)
    return slots[:n]
allocation.alloc_token_slots=allocate
allocation.attention_backends = lambda: ("fa4", "fa4")
# Preserve the real req-to-token writer for all page sizes. The pooled backing inventory
# substitutes for a full server. Assert every paged allocator input against its host mirror.
def paged(tree,cur,cur_cpu,nxt,nxt_cpu,last_loc,n,**kw):
    if tree.check:
        assert torch.equal(cur.cpu(),cur_cpu) and torch.equal(nxt.cpu(),nxt_cpu)
        assert torch.equal(last_loc,kw["batch"].req_to_token_pool.req_to_token[kw["req_pool_indices"],(cur-1).long()])
    return allocate(tree,n)
allocation.ALLOC_EXTEND_FUNCS["cuda"]=paged

def batch(n,pg,variant,check):
    reqs=[NS(kv=NS(kv_committed_len=30+i,kv_allocated_len=(
        32+i if variant==0 or variant==2 and i%2 else 128)),decode_batch_idx=7,
        sampling_params=NS(top_k=(64 if variant!=2 else [1,32,64,128][i%4]))) for i in range(n)]
    tree=NS(token_to_kv_pool_allocator=NS(page_size=pg),called=[],check=check)
    r=NS(device=dev,batch_size=lambda:n,reqs=reqs,token_to_kv_pool_allocator=tree.token_to_kv_pool_allocator,
         tree_cache=tree,req_to_token_pool=NS(req_to_token=torch.arange(max(n,1)*256,device=dev,dtype=torch.int32).view(-1,256)),
         req_pool_indices=torch.arange(n-1,-1,-1,device=dev,dtype=torch.int64),hisparse_coordinator=None,evictions=[])
    r.maybe_evict_swa=lambda:r.evictions.append(1)
    return r

def state(m):return m.DFlashDraftInputV2.create_idle_input(dev)
def snapshot(m,b):
    return (b.seq_lens_cpu.tolist(), b.seq_lens_sum,m.nxt_kv_lens_cpu.tolist(),m.nxt_kv_lens_sum,
            m.max_top_k,m.uniform_top_k_value,[r.decode_batch_idx for r in b.reqs],
            [r.kv.kv_allocated_len for r in b.reqs],list(b.tree_cache.called),b.evictions,
            b.req_to_token_pool.req_to_token.cpu().tolist())

cases=0
for planned in (False,True):
    def ctx(_):return (s,torch.cuda.stream(s)) if planned else (None,contextlib.nullcontext())
    orig._get_overlap_plan_stream=other._get_overlap_plan_stream=ctx
    for size in (0,1,3,16,31,32,65):
        for pg in (1,4,16):
            for route in (0,1,2):
                states=[]
                for module in (orig,other):
                    b=batch(size,pg,route,True); info=state(module)
                    info.prepare_for_decode(b)
                    torch.cuda.synchronize()
                    states.append(snapshot(info,b) if size else b.evictions)
                assert states[0]==states[1], (planned,size,pg,route)
                cases+=1

# Inputs with no free slots must still fail before advancing clocks or publishing updated mirrors.
for module in (orig,other):
    b=batch(4,1,0,True);info=state(module)
    def oom(*args):raise RuntimeError("planted allocation failure")
    allocation.alloc_token_slots=oom
    try:info.prepare_for_decode(b)
    except RuntimeError as e:assert str(e)=="planted allocation failure"
    else:raise AssertionError("missed OOM")
    assert not hasattr(b,"seq_lens_sum") and all(r.decode_batch_idx==7 for r in b.reqs)
allocation.alloc_token_slots=allocate

# Independent A/A positions in each paired block. Replay is inappropriate here:
# this CPU code must prepare the next batch while a forward may be queued.
rows=[]
for planned in (False,True):
    for size in (1,4,16,32,63):
        for route in (0,1):
            order=[(orig,"A"),(other,"D"),(orig,"C"),(other,"D"),(orig,"C"),(orig,"A")]
            for m,arm in order:
                m._get_overlap_plan_stream=lambda _: (s,torch.cuda.stream(s)) if planned else (None,contextlib.nullcontext())
                b=batch(size,1,route,False)
                raw=[]
                for k in range(36):
                    info=state(m)
                    for i,r in enumerate(b.reqs):r.kv.kv_allocated_len=(32+i if route==0 else 128)
                    torch.cuda.synchronize()
                    tic=time.perf_counter_ns()
                    info.prepare_for_decode(b)
                    enqueue=(time.perf_counter_ns()-tic)/1000
                    torch.cuda.synchronize()
                    wall=(time.perf_counter_ns()-tic)/1000
                    if k>=4:raw.append([enqueue,wall])
                rows.append(dict(stream=planned,size=size,needed=route==0,arm=arm,us=raw))
args.out.write_text(json.dumps(dict(cases=cases,rows=rows,oom_controls=2),separators=(",",":"))+"\n")
print("DFLASH_PREPARE_PASS",cases, flush=True)
for b in (1,4,16,32):
    f=lambda side:median(pair[0] for r in rows if r["size"]==b and not r["stream"] and r["needed"] and r["arm"]==side for pair in r["us"])
    print(b,f("A"),f("C"),f("D"))
