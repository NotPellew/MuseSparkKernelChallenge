#!/usr/bin/env python3
"""C7 driver: build a candidate, capture its CUDA graph as the judge does, then
  (a) --reps N: event-time N cold-L2 replays (rc.Timer.time_graph) -> prints C7_TIME median/min us
  (b) --iters K: K profiler ranges (cudaProfilerStart/Stop) each = flush, replay graph once, sync (ncu --profile-from-start off)
  --nvtx: wrap each replay in an NVTX range (for ncu --nvtx range profiling experiments)
usage: c7_drv.py <cand.py> --problem muse_decode_layer --shape '...' [--reps 100] [--iters 3]
"""
import argparse, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ap = argparse.ArgumentParser()
ap.add_argument("file"); ap.add_argument("--problem", default="muse_decode_layer")
ap.add_argument("--shape", required=True)
ap.add_argument("--reps", type=int, default=0); ap.add_argument("--iters", type=int, default=0)
ap.add_argument("--nvtx", action="store_true")
a = ap.parse_args()
import torch
import replica_core as rc
path = Path(a.file).resolve()
env = rc.gpu_env()
prob = rc.Problem(a.problem, small_weights=env["mem_gb"] < 40)
weights = prob.make_weights(prob.scored()) if prob.has_weights else None
side = rc.Side("submission", path, "submission", prob, weights, rc.sandbox_dir("okc_c7_"), clone_weights=False)
case = rc.parse_shape(a.shape); case.setdefault("load", "adhoc")
lab = rc.case_label(case)
static = rc.clone_data(prob.make_input(case, rc.stable_seed(lab), weights))
timer = rc.Timer(flush_mb=512, gate_us=0)
for _ in range(3):
    side.call(static)
torch.cuda.synchronize()
g, _ = rc.capture(lambda: side.call(static))
print(f"[c7] {path.name} shape={lab}", flush=True)
for _ in range(5):
    g.replay()
torch.cuda.synchronize()
if a.reps:
    ts = [timer.time_graph(g) / 1e3 for _ in range(a.reps)]
    print(f"C7_TIME reps={a.reps} median_us={statistics.median(ts):.2f} min_us={min(ts):.2f} "
          f"p10_us={sorted(ts)[len(ts)//10]:.2f}", flush=True)
if a.iters:
    cudart = torch.cuda.cudart()
    for i in range(a.iters):
        timer.flush(); torch.cuda.synchronize()
        cudart.cudaProfilerStart()
        if a.nvtx: torch.cuda.nvtx.range_push(f"c7_replay_{i}")
        g.replay(); torch.cuda.synchronize()
        if a.nvtx: torch.cuda.nvtx.range_pop()
        cudart.cudaProfilerStop()
        print(f"[c7] profiled replay {i} done", flush=True)
print("C7_DRV OK", flush=True)
