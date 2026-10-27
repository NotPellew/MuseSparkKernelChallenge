"""Local per-kernel CUPTI breakdown (sm_120; for spotting gross inefficiency only, never for tuning)."""
import importlib.util, sys, os, statistics, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import harness_local as H
import reference
ap = argparse.ArgumentParser()
ap.add_argument("cand"); ap.add_argument("--shapes", default="scored"); ap.add_argument("--override", default="")
args = ap.parse_args()
mod = H.load_module(args.cand)
W = H.local_weights()
state = mod.prepare({k: v.clone() for k, v in W.items()})
if args.override:
    # bs:v1key/c1/v2key/c2/pdl  e.g. 256:8,1,2,2/2/8,1,2,2/2/1
    for tok in args.override.split(";"):
        b, rest = tok.split(":")
        k1, c1, k2, c2, pdl = rest.split("/")
        a1 = list(map(int, k1.split(","))); a2 = list(map(int, k2.split(",")))
        state["table"][int(b)] = (mod._vid(*a1[:5], 1, 0, a1[5] if len(a1) > 5 else 0), int(c1),
                                  mod._vid(*a2[:5], 0, 0, a2[5] if len(a2) > 5 else 0), int(c2), int(pdl))
from torch.profiler import ProfilerActivity, profile
flush = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda")
EXP_BYTES = 3 * 4096 * 4096 * (0.5 + 1 / 16)
for bs, dist in H.parse_shapes(args.shapes):
    data = reference.generate_input(bs, "ep8", seed=4242 + bs, dist=dist)
    ids = data["topk_ids"]
    loc = ids[(ids >= 0) & (ids < 32)]
    ne = int(loc.unique().numel()); npairs = int(loc.numel())
    cnt = torch.bincount(loc.long(), minlength=32)
    fn = lambda: mod.kernel_fn(data, state)
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(20):
            flush.neg_(); g.replay()
        torch.cuda.synchronize()
    evs = [e for e in prof.profiler.kineto_results.events() if e.device_type() == torch.autograd.DeviceType.CUDA and e.duration_ns() > 0]
    evs.sort(key=lambda e: e.start_ns())
    per = {}
    spans = []; cur = None
    for e in evs:
        n = e.name()
        if "neg_kernel" in n:
            if cur: spans.append(cur[1] - cur[0])
            cur = None; continue
        key = "K1" if "true" in n.split("moe_gemm")[-1][:40] and "moe_gemm" in n else ("K2" if "moe_gemm" in n else ("K3" if "combine" in n else n[:30]))
        per.setdefault(key, []).append(e.duration_ns() / 1e3)
        s0, s1 = e.start_ns(), e.start_ns() + e.duration_ns()
        cur = (s0, s1) if cur is None else (min(cur[0], s0), max(cur[1], s1))
    if cur: spans.append(cur[1] - cur[0])
    span = statistics.median(spans) / 1e3
    mb = ne * EXP_BYTES / 1e6
    parts = " ".join(f"{k}={statistics.median(v):.1f}" for k, v in per.items())
    print(f"bs={bs:<4} {dist:<6} experts={ne:2d} pairs={npairs:4d} maxtok={int(cnt.max()):3d} MB={mb:6.0f} span={span:7.1f}us "
          f"-> {mb / span * 1e-3:.2f} TB/s | {parts}", flush=True)
