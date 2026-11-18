"""Multi-layer graph replay on the release stack, using the same GPU expert surrogate on both arms."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

from sglang.srt.layers.moe.muse_spark_wgs import runner
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
from sglang.srt.model_executor.runner_backend.cuda_graph_dedup_mixin import DedupedCudaGraphRegistry
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    BreakableCUDAGraph, BreakableCUDAGraphCapture, enable_breakable_cuda_graph,
)

import node_image
import standin_wgs

p = argparse.ArgumentParser()
p.add_argument("arm", choices=("parent", "D"))
p.add_argument("out", type=Path)
p.add_argument("--depth", type=int, default=60)
a = p.parse_args()
t = torch
t.set_grad_enabled(False)
dev = t.device("cuda", 0)
t.cuda.set_per_process_memory_fraction(min(1., 8 * 2**30 / t.cuda.get_device_properties(dev).total_memory))
t.manual_seed(195)
norm = nn.Identity()
ext = standin_wgs.StandInExt(standin_wgs.csrc_constants(Path(runner.__file__).resolve().parents[6]), lo=64)
ext.weighted = True
layers = []
for idx in range(a.depth):
    weights = [t.zeros(1, device=dev) for _ in range(4)]
    weights.append((2 * t.randint(0, 2, (4096,), device=dev) - 1).to(t.bfloat16))
    fast = runner.FastMoe(weights=weights, local_start=64, defines=(), ext=ext, post_expert_norm=norm, device=dev)
    layers.append(node_image.make_layer(MuseSpark1xFp4Experts, fast))

pool = t.cuda.graph_pool_handle()
registry = DedupedCudaGraphRegistry()
stream = t.cuda.Stream()
sizes = [16384, 8193, 8192]
def live_inputs(n):
    x = t.randn((n,4096),dtype=t.bfloat16,device=dev)
    slots = t.arange(8, device=dev,dtype=t.int32)[None,:]
    row = t.arange(n,device=dev,dtype=t.int32)[:,None]
    ids = (row * 3 + slots * 32) % 256
    weights = t.rand((n,8),device=dev)
    return x, ids, weights / weights.sum(1,keepdim=True)

buffers = live_inputs(max(sizes))
y = t.empty_like(buffers[0])
def forward(n):
    x,ids,w = [v[:n] for v in buffers]
    h = x
    for layer in layers:
        h = layer._forward_marlin(h, w, ids, norm)
    y[:n].copy_(h)

def route(n, variant):
    x,ids,w = live_inputs(n)
    if variant == 1:  # all 8 routes local, forcing splits
        ids = 64 + (ids // 32 + (t.arange(n,device=dev,dtype=t.int32)[:,None] % 32)) % 32
    elif variant == 2:
        ids = ids % 64  # no local route
    return x,ids,w

def put(inputs):
    for dest, src in zip(buffers, inputs):
        dest[:len(src)].copy_(src)

peak = []
graphs = {}
results = {}
reference = {}
def stats(tag):
    peak.append([tag,t.cuda.memory_allocated(),t.cuda.memory_reserved(),t.cuda.max_memory_allocated(),t.cuda.max_memory_reserved()])

with enable_breakable_cuda_graph():
    for n in sizes:
        put(route(n,0))
        forward(n)
        t.cuda.synchronize()
        t.cuda.empty_cache()
        stats(f"warm-{n}")
        g = BreakableCUDAGraph(registry)
        before = len(ext.launches)
        barrier = []
        with BreakableCUDAGraphCapture(g,pool,stream,barrier_fn=lambda:barrier.append(1)):
            forward(n)
        t.cuda.synchronize()
        expected = a.depth * (8 if n == 16384 else 4)
        assert len(g._segments) == a.depth+1 and len(barrier) == len(g._break_fns) == a.depth
        assert len(ext.launches)-before == (expected if a.arm=="D" else 0)
        graphs[n] = g
        results[n] = {"segments": len(g._segments),"barriers":len(barrier),"recorded_grouped":len(ext.launches)-before}
        stats(f"capture-{n}")
    registry.seal()
    # Replay in both directions after all captures, to exercise exec updates and graph-pool aliases.
    for n in sizes + list(reversed(sizes)):
        g = graphs[n]
        for variant in (0,1,2):
            inp = route(n,variant)
            put(inp)
            forward(n)
            expected = y[:n].clone()
            before = len(ext.launches)
            g.replay()
            t.cuda.synchronize()
            assert t.equal(expected,y[:n]), (n, variant)
            assert (len(ext.launches) == before) == (a.arm=="D")
            assert bool(y[:n].any()) == (variant != 2)
            del inp,expected
        put(route(n,0))
        for _ in range(2):
            g.replay()
        t.cuda.synchronize()
        trials = results[n].setdefault("trials", [])
        for _ in range(8):
            start,end=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
            start.record()
            tic=time.perf_counter_ns()
            g.replay()
            enqueue=(time.perf_counter_ns()-tic)/1e6
            end.record()
            end.synchronize()
            trials.append({"enqueue_ms":enqueue,"wall_ms":(time.perf_counter_ns()-tic)/1e6,"stream_ms":start.elapsed_time(end)})
        stats(f"replay-{n}")
    group_stats = registry.stats()
    t.cuda.synchronize()
    registry.close()
record = dict(arm=a.arm,depth=a.depth,device=t.cuda.get_device_name(),sizes=results,graphs_and_exec_groups=group_stats,
              memory=peak,checked_outputs=6*len(sizes))
assert max(v[-1] for v in peak) <= 8*2**30
a.out.write_text(json.dumps(record,indent=1)+"\n")
print("MULTILAYER_REPLAY_PASS",a.arm,group_stats,flush=True)
