"""Judge-like replay stress: kernel_fn captured ONCE per shape into a CUDA graph; every replay gets fresh inputs copied
into the captured input buffers (new routing + activations), a cold L2 (256 MB write before), and a reference check.
usage: python r11/judgelike.py <cand.py> bs[:dist],... [reps]"""
import os, sys
import torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import harness_local as H
import reference
mod = H.load_module(sys.argv[1])
mod.VERBOSE = False
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 100
w = H.local_weights()
st = mod.prepare(w)
print("mode", st["mode"], flush=True)
flush = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda")
bad_total = 0
for spec in sys.argv[2].split(","):
    bs, dist = (spec.split(":") + ["normal"])[:2]
    bs = int(bs)
    d0 = reference.generate_input(bs, "ep8", 7000 + bs, dist=dist)
    static = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d0.items()}
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod.kernel_fn(static, st)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = mod.kernel_fn(static, st)
    bad = 0
    worst = 0.0
    for r in range(reps):
        d = reference.generate_input(bs, "ep8", 8000 + 31 * r + bs, dist=dist)
        for k in ("hidden_states", "topk_ids", "topk_weights"):
            static[k].copy_(d[k])
        flush.add_(1.0)
        g.replay()
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(d, out, w)
        if not ok:
            bad += 1
            if bad <= 3:
                print(f"  bs{bs} {dist} rep {r} FAIL {msg}", flush=True)
    bad_total += bad
    print(f"bs{bs} {dist}: {reps - bad}/{reps} pass", flush=True)
    del g
print("ALL OK" if bad_total == 0 else f"FAIL {bad_total}")
