"""Local per-kernel times of fsk vs the board path (CUPTI, eager, cold-ish L2). usage: prof_fsk.py <cand> [bs ...]"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch
import harness_local as hl
import reference
from torch.profiler import ProfilerActivity, profile
mod = hl.load_module(sys.argv[1])
mod.FSK_ALWAYS_BUILD = True
if os.environ.get('FSK_LOCAL'):
    mod.FSK_LOCAL = tuple(int(v) for v in os.environ['FSK_LOCAL'].split(','))
mod.FSK_TABLE = {}
mod.WS_TABLE = {}
mod.KW_TABLE = {}
W = hl.local_weights()
st = mod.prepare(W)
key = tuple(mod.FSK_VARIANTS[0])
flush = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda")
for bs in [int(b) for b in sys.argv[2:]] or [8]:
    d = reference.generate_input(bs, "ep8", 77 + bs)
    x, ids, tw = d["hidden_states"], d["topk_ids"].to(torch.int32).contiguous(), d["topk_weights"].float().contiguous()
    for _ in range(3):
        mod._fsk_run(x, ids, tw, st, key, 0, 32)
        mod._fused(x, ids, tw, st, mod._pick(st, bs), 0, 32)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            flush.neg_()
            mod._fsk_run(x, ids, tw, st, key, 0, 32, parts=15)
            flush.neg_()
            mod._fused(x, ids, tw, st, mod._pick(st, bs), 0, 32)
        torch.cuda.synchronize()
    agg = {}
    for e in prof.profiler.kineto_results.events():
        if e.device_type() == torch.autograd.DeviceType.CUDA and e.duration_ns() > 0:
            n = e.name()[:60]
            agg.setdefault(n, []).append(e.duration_ns() / 1e3)
    print(f"bs{bs}:")
    for n, v in sorted(agg.items(), key=lambda kv: -sum(kv[1])):
        print(f"  {sum(v) / len(v):8.1f} us x{len(v):2d}  {n}")
