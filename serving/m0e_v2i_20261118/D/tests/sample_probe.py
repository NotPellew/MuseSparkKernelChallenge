"""Paired full probability builder with tied/crowded logits, no RNG changes and independent FP64 reference."""
import argparse, importlib.util, json, sys, time
from pathlib import Path
from statistics import median
from types import SimpleNamespace as NS
import torch
from sglang.srt.speculative import dflash_utils as stock

assert Path(stock.__file__).read_bytes() == Path("/pinned.py").read_bytes()
torch.set_grad_enabled(False)
torch.manual_seed(437)
p=argparse.ArgumentParser();p.add_argument("other",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
sp=importlib.util.spec_from_file_location("trial_dflash_utils",a.other);trial=importlib.util.module_from_spec(sp);sys.modules[sp.name]=trial;sp.loader.exec_module(trial)
rows=[];count=0
def run(m,x,info,width,size,high,uni,sparse):
    return m.build_speculative_verify_target_probs(next_token_logits=x,sampling_info=info,draft_token_num=width,bs=size,
                    max_top_k=high,uniform_top_k_value=uni,use_sparse_topk=sparse)

worst=0.0
for size,width,vocab in [(1,1,67),(3,5,133),(9,8,251)]:
    for dtype in (torch.float32,torch.bfloat16):
        x=torch.randn((size*width,2*vocab),dtype=dtype,device="cuda")[:,::2]
        x[:,::7]=.5
        for topks in ([1]*size,[11]*size,[1,5,11]*size,[vocab+1]*size,[-1,2,11]*size):
            ks=list(topks[:size])
            info=NS(temperatures=torch.linspace(.5,1.7,size,device="cuda")[:,None],top_ks=torch.tensor(ks,device="cuda",dtype=torch.int32),
                    top_ps=torch.linspace(.8,.97,size,device="cuda"),need_top_k_sampling=True)
            for nk, np, hint, sparse in [(True,False,True,True),(True,True,True,True),(True,True,False,True),(False,True,True,True),(True,True,True,False)]:
                info.need_top_k_sampling=nk; info.need_top_p_sampling=np
                high=max(1,max(ks)) if hint else None
                uni=ks[0] if hint and len(set(ks))==1 else None
                y,z=(run(m,x,info,width,size,high,uni,sparse) for m in (stock,trial))
                assert torch.equal(y,z) and torch.isfinite(z).all(),(size,width,dtype,ks,nk,np,hint,sparse)
                if nk and not np and 0 < max(ks) < vocab:
                    # Condition FP64 softmax on the exact selected support. Tied PyTorch
                    # top-k choices are additionally checked by full-tensor equality above.
                    logits=x.double().view(size,width,vocab)/info.temperatures.double().view(size,1,1)
                    ref=torch.softmax(logits.masked_fill(y==0,-torch.inf),-1)
                    err=[(v.double()-ref).square().sum() for v in (y,z)]
                    assert err[1] <= 1.25*err[0]
                    worst=max(worst, float(err[1]/err[0]) if err[0] else 0.)
                count+=1

# Full 202,048-token vocabulary; both implementations see the same resident inputs.
for size in (1,4,16,32):
    width,vocab=8,202048
    x=torch.randn((size*width,vocab),dtype=torch.float32,device="cuda")
    for uniform in (True,False):
        ks=[64]*(size) if uniform else [1 if i%2 else 64 for i in range(size)]
        info=NS(temperatures=torch.ones((size,1),device="cuda"),top_ks=torch.tensor(ks,dtype=torch.int32,device="cuda"),
                need_top_k_sampling=True,need_top_p_sampling=False)
        high,uni=max(ks),ks[0] if uniform else None
        refs=[run(m,x,info,width,size,high,uni,True) for m in (stock,trial)]
        assert torch.equal(*refs);del refs
        for mod,arm in [(stock,"A"),(trial,"D"),(stock,"C"),(trial,"D"),(stock,"C"),(stock,"A")]:
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            vals=[]
            for i in range(20):
                torch.cuda.synchronize(); tic=time.perf_counter_ns()
                y=run(mod,x,info,width,size,high,uni,True);enqueue=(time.perf_counter_ns()-tic)/1000
                torch.cuda.synchronize();wall=(time.perf_counter_ns()-tic)/1000
                if i>=4:vals.append([enqueue,wall])
                del y
            rows.append(dict(bs=size,uniform=uniform,arm=arm,us=vals,peak_increment_bytes=torch.cuda.max_memory_allocated()-allocated))
a.out.write_text(json.dumps(dict(rows=rows,numerical_cases=count,fp64_error_ratio=worst),separators=(",",":"))+"\n")
print("DFLASH_PROBS_PASS",count,worst)
for size in (1,4,16,32):
    print(size,[[round(median(y[k] for r in rows if r['bs']==size and r['uniform'] and r['arm']==arm for y in r['us']),1) for k in (0,1)] for arm in ('A','C','D')])
