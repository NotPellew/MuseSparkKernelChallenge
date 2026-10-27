import os
import sys
import torch

root = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
problem = os.path.join(root, "problems/moe_w4a16")
sys.path.insert(0, problem)
import harness_local as H
import reference

mod = H.load_module(os.path.join(problem, "cand_r11_f3.py"))
mod.VERBOSE = False
w = H.local_weights()
st = mod.prepare(w)
choice512 = st["table"][512]
st512 = dict(st)
st512["table"] = {b: choice512 for b in mod.BUCKETS}
print("choice512", choice512[:5], "expected live variants", mod._vid(8,2,2,2,146,1,0,0,2), mod._vid(8,2,2,2,658,0,0,0,2), flush=True)
assert choice512[0] == 3 and choice512[2] == 12
flush = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda")
bad = 0
for bs, reps in ((256, 20), (300, 20), (328, 100)):
    print("bs", bs, "smem", mod._EXT.variant_smem(3, bs), mod._EXT.variant_smem(12, bs), "limit", mod._SMEM_MAX, flush=True)
    assert mod._smem_ok(3, bs) and mod._smem_ok(12, bs)
    d0 = reference.generate_input(bs, "ep8", 31000 + bs)
    static = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d0.items()}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            mod.kernel_fn(static, st512)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = mod.kernel_fn(static, st512)
    for r in range(reps):
        d = reference.generate_input(bs, "ep8", 32000 + 41 * r + bs)
        for key in ("hidden_states", "topk_ids", "topk_weights"):
            static[key].copy_(d[key])
        flush.add_(1.0)
        graph.replay()
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(d, out, w)
        if not ok:
            bad += 1
            print("FAIL", bs, r, msg, flush=True)
    print("forced bucket512", bs, f"{reps - bad}/{reps} PASS", flush=True)
    del graph, out, static, d0, d
    torch.cuda.empty_cache()
print("ALL OK" if bad == 0 else f"FAIL {bad}", flush=True)
sys.exit(0 if bad == 0 else 1)
