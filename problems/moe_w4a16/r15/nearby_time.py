"""Local graph timing (cold-L2 flush, median) of two frozen candidates at nearby batch sizes (sanity: no drastic
slowdown; the local GPU is DRAM-bound, so only large differences mean anything).
usage: python r15/nearby_time.py <a.py> <b.py> bs[,bs...]"""
import os, sys, statistics
import torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import harness_local as H
import reference
bss = [int(b) for b in sys.argv[3].split(",")]
w = H.local_weights()
flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")
res = {}
for path in sys.argv[1:3]:
    mod = H.load_module(path)
    mod.VERBOSE = False
    st = mod.prepare(w)
    for bs in bss:
        d = reference.generate_input(bs, "ep8", 555 + bs)
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod.kernel_fn(d, st)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = mod.kernel_fn(d, st)
        ts = []
        for r in range(15):
            flush.add_(1.0)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3)
        ok, msg = reference.check_implementation(d, out, w)
        res[(path, bs)] = (statistics.median(ts), ok)
        del g
    del st, mod
    torch.cuda.empty_cache()
for bs in bss:
    (ta, oka), (tb, okb) = res[(sys.argv[1], bs)], res[(sys.argv[2], bs)]
    print(f"bs{bs:5d}: {ta:8.1f} us {oka} | {tb:8.1f} us {okb} | ratio {tb / ta:.3f}")
