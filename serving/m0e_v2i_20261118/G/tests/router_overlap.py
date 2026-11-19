"""Time the actual model fork/join with real shapes and explicit one-device transport."""
import argparse
import json
import statistics
from pathlib import Path
from types import SimpleNamespace
import torch
from router_gpu import execute_branch, functions
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
from router_local_gpu import REL, read_tensor, router_class, time_graphs
from sglang.kernels.ops.moe.muse_spark_routing import fused_muse_spark_routing
import norm_probe

class Group:
    world_size, rank_in_group = 8, 0

    def all_gather_into_tensor(self,dst,src):
        dst.view(self.world_size,*src.shape).copy_(src.expand(self.world_size,*src.shape))


class Terminal:
    use_marlin, post_expert_norm = True, None

    def __call__(self, pooled, weights, ids, norm, *, packed_topk_ids, **kw):
        return pooled,weights,ids,packed_topk_ids


def measure_one(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        live = fn()
    values=[]
    for _ in range(8):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(8):
            graph.replay()
        b.record()
        b.synchronize()
        values.append(a.elapsed_time(b)/8)
    return dict(ms=statistics.median(values),samples=values)


def profile(fn,path):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))
    events=json.loads(path.read_text())["traceEvents"]
    ops=sorted((e for e in events if e.get("cat") in {"kernel","gpu_memcpy","gpu_memset"}),key=lambda e:e["ts"])
    apis={e["args"]["correlation"]:e for e in events if e.get("cat") in {"cuda_runtime","cuda_driver"}
          and "correlation" in e.get("args",{})}
    origin=min(apis[e["args"]["correlation"]]["ts"] for e in ops)
    assert len({op["args"]["stream"] for op in ops})==2
    return [dict(name=e["name"],stream=e["args"]["stream"],ts=e["ts"]-origin,dur=e["dur"],
                 submit=apis[e["args"]["correlation"]]["ts"]-origin,
                 submit_dur=apis[e["args"]["correlation"]]["dur"]) for e in ops]


def bench(t,args,group,gate,model,old,new,gemm,norm,route):
    x=torch.randn(t//8,8192,device="cuda",dtype=torch.bfloat16)
    full=x.repeat(8,1)
    local_logits=gate.forward_split2(full)[:len(x)].clone()
    pooled=norm(gemm(x,model.pre_expert_proj.weight))
    global_logits=local_logits.repeat(8,1)
    router_buffer = torch.zeros_like(full)
    calls={"F":lambda: old(model,x,row_shard=True,total_rows=t),
           "G":lambda: new(model,x,row_shard=True,total_rows=t,router_buffer=router_buffer)}
    results=[fn() for fn in calls.values()]
    assert all(torch.equal(a,b) for a,b in zip(*results))
    del results
    clean=time_graphs(calls["F"],calls["G"])
    components={
        "pool_gemm_norm":lambda: norm(gemm(x,model.pre_expert_proj.weight)),
        "router_F":lambda: gate.forward_split2(full),
        "router_G":lambda: model._owned_router_logits(x,None,router_buffer,True),
        "top8":lambda: route(None,global_logits,8,True,want_packed=True),
    }
    for name,src in (("wide_copy",x),("pool_copy",pooled),("logit_copy",local_logits)):
        def copy(src=src):
            dst=src.new_empty((t,src.shape[1]))
            group.all_gather_into_tensor(dst,src)
            return dst
        components[name]=copy
    single={name:measure_one(fn) for name,fn in components.items()}
    traces={arm:profile(fn,args.work/f"{arm}-{t}.json") for arm,fn in calls.items()}
    print("OVERLAP_CELL",t,clean["median_ms"],{k:round(v["ms"],4) for k,v in single.items()},flush=True)
    return dict(rows=t,combined_ms=dict(F=clean["median_ms"]["b_full"],G=clean["median_ms"]["e_local"]),
                blocks=clean["blocks"],isolated=single,eager=traces,matching_outputs=True)


def main(args):
    props=torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1.,(8<<30)/props.total_memory))
    torch.manual_seed(14481)
    group=Group()
    rowpath="python/sglang/srt/layers/layernorm_sp.py"
    old,_=execute_branch(args.parent,args.parent/rowpath,group)
    new,_=execute_branch(args.candidate,args.candidate/rowpath,group)
    gemm=functions(args.candidate/REL,("_row_shard_gemm",),{"torch":torch,"bf16_gemm_dispatch":bf16_gemm_dispatch})._row_shard_gemm
    old.__globals__["_row_shard_gemm"]=new.__globals__["_row_shard_gemm"]=gemm
    cls,sh=router_class(args.candidate)
    gate=cls(8192,256,torch.float32)
    slices=json.loads((args.weights/"slices.json").read_text())["slices"]
    prefix="model.language_model.layers.30.mlp.gate."
    gate.weight=torch.nn.Parameter(read_tensor(args.weights,slices,prefix+"weight"),requires_grad=False)
    gate._build_split2()
    bias=read_tensor(args.weights,slices,prefix+"e_score_correction_bias")
    def route(_,logits,k,renorm,*,want_packed):
        return fused_muse_spark_routing(logits,bias,k,1.,1.,router_score_division_eps=1e-15,want_packed=want_packed)
    norm_probe.SOURCE=args.candidate/"python/sglang/srt/layers/muse_spark/muse_spark_layers.py"
    norm=norm_probe.make_norm(norm_probe.load_norm(),torch.bfloat16)
    side=torch.cuda.Stream()
    model=SimpleNamespace(gate=gate,router_in_fp32=True,nvfp4_checkpoint=True,top_k=8,pre_expert_norm=norm,
             pre_expert_proj=SimpleNamespace(weight=torch.randn(4096,8192,dtype=torch.bfloat16,device="cuda")),
             experts=Terminal(),_side_stream=lambda:side,_routing_op=lambda:route)
    model._owned_router_logits=group.owned_fn.__get__(model)
    cells=[bench(t,args,group,gate,model,old,new,gemm,norm,route) for t in (4096,8192,8624,16384)]
    (args.work/"router_overlap.json").write_text(json.dumps(dict(source_sha256=sh,patch_md5=args.md5,device=props.name,
        cells=cells,scope="one physical GPU, repeated rank tile device copy in place of collective"),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("parent","candidate","weights","work"):
        parser.add_argument("--"+field,type=Path,required=True)
    parser.add_argument("--md5",required=True)
    with torch.no_grad():
        main(parser.parse_args())
