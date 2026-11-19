"""Queue the applied router fork and join at full width on one GPU. Remote ranks use reference logits."""
import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from router_gpu import ExpertsTerminal, execute_branch
from router_local_gpu import read_tensor, router_class
from sglang.kernels.ops.moe.muse_spark_routing import fused_muse_spark_routing

COUNT = 2000
TP = 8
ROW_PATH = "python/sglang/srt/layers/layernorm_sp.py"

class Peers:
    world_size = TP
    rank_in_group = TP - 1

    def all_gather_into_tensor(self, dest, local):
        c = len(local)
        if dest.size(1) == 64:
            # Synthetic independent pooling work runs on main before the join.
            dest.view(TP, c, 64).copy_(local.expand(TP, c, 64))
        else:
            assert local.dtype == torch.float32 and local.shape[1] == 256
            dest.copy_(self.peer_logits)
            dest[self.rank_in_group*c:(self.rank_in_group+1)*c].copy_(local)

def one(rows, args, gate, group, old, new, side, route):
    stride = (rows+TP-1)//TP
    start = group.rank_in_group*stride
    states = dict(gate=gate, router_in_fp32=True, nvfp4_checkpoint=True, pre_expert_norm=None,
                  top_k=8, experts=ExpertsTerminal(), _side_stream=lambda: side, _routing_op=lambda: route)
    f = SimpleNamespace(**states, pre_expert_proj=None)
    g = SimpleNamespace(**states, pre_expert_proj=SimpleNamespace(weight=None))
    g._owned_router_logits = group.owned_fn.__get__(g)
    new.__globals__["_row_shard_gemm"] = lambda x, _: x[:, :64].contiguous()
    inputs, peer, expected = [], [], []
    for _ in range(2):
        x = torch.randn(rows, 8192, device="cuda", dtype=torch.bfloat16)
        logits = gate.forward_split2(x)
        ref = old(f, x)
        expected.append(ref)
        inputs.append(torch.nn.functional.pad(x[start:], (0, 0, 0, stride-(rows-start))))
        peer.append(torch.nn.functional.pad(logits, (0, 0, 0, stride*TP-rows)))
        del x, logits
    assert all(not torch.equal(a,b) for a,b in zip(*expected))
    x = inputs[0].clone()
    group.peer_logits = peer[0].clone()
    # Every oracle comes from the full parent's actual router and production fused top-k.
    router_buffer = x.new_zeros((rows,x.size(1)))
    call = lambda: new(g,x,row_shard=True,total_rows=rows,router_buffer=router_buffer)
    for epoch in range(2):
        x.copy_(inputs[epoch])
        group.peer_logits.copy_(peer[epoch])
        assert all(torch.equal(a,b) for a,b in zip(call(),expected[epoch],strict=True))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = call()
    bad = torch.zeros((), dtype=torch.bool, device="cuda")
    for i in range(COUNT):
        epoch = i % 2
        x.copy_(inputs[epoch])
        group.peer_logits.copy_(peer[epoch])
        graph.replay()
        for actual, target in zip(out, expected[epoch],strict=True):
            bad.logical_or_((actual != target).any())
    assert not bad.item(), (rows, "queued replay output differs from parent")
    # Show the oracle checks the owned tail as well as the seven remote slices.
    x.copy_(inputs[1])
    group.peer_logits.copy_(peer[0])
    graph.replay()
    assert all(torch.equal(a[:start],b[:start]) for a,b in zip(out,expected[0]))
    assert all(torch.equal(a[start:],b[start:]) for a,b in zip(out,expected[1]))
    assert not torch.equal(out[1][start:],expected[0][1][start:])
    print("QUEUED_ROUTER_PASS", rows, COUNT, flush=True)
    group.peer_logits = None
    return dict(rows=rows, queued=COUNT, compared_outputs=["weights","ordered_ids","packed_ids"], mixed_epoch_caught=True)

def main(args):
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1., (8<<30)/props.total_memory))
    torch.manual_seed(89121)
    group = Peers()
    old,_ = execute_branch(args.parent,args.parent/ROW_PATH,group)
    new,_ = execute_branch(args.candidate,args.candidate/ROW_PATH,group)
    cls,sh = router_class(args.candidate)
    gate = cls(8192,256,torch.float32)
    weights=json.loads((args.weights/"slices.json").read_text())["slices"]
    key="model.language_model.layers.30.mlp.gate."
    gate.weight=torch.nn.Parameter(read_tensor(args.weights,weights,key+"weight"),requires_grad=False)
    bias=read_tensor(args.weights,weights,key+"e_score_correction_bias")
    gate._build_split2()
    def route(_, logits, k, renorm, *, want_packed):
        return fused_muse_spark_routing(logits,bias,k,1.,1.,router_score_division_eps=1e-15,want_packed=want_packed)
    side=torch.cuda.Stream()
    cases=[]
    for rows in (4096,4097,8192,8624,16384):
        cases.append(one(rows,args,gate,group,old,new,side,route))
        gc.collect()
        torch.cuda.empty_cache()
    (args.work/"router_replay.json").write_text(json.dumps(dict(source_sha256=sh, device=props.name,
        patch_md5=args.md5,rank=group.rank_in_group,cases=cases,
        scope="one GPU; synthetic pool and reference remote logits; production two-stream control path"),indent=2)+"\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("parent","candidate","weights","work"):
        parser.add_argument("--"+field,type=Path,required=True)
    parser.add_argument("--md5",required=True)
    with torch.no_grad():
        main(parser.parse_args())
