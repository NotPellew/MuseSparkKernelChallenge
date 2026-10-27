"""Judge-like replay check (local, correctness only): per shape capture kernel_fn ONCE on static buffers, then for N
fresh inputs: copy into the static buffers, cold L2 (read a 256 MB buffer), replay, reference check of every replay.
usage: python r17/jl.py <cand.py> <reps> [bs:dist,...]"""
import os, sys, time
import torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import harness_local as H
import reference

cand, reps = sys.argv[1], int(sys.argv[2])
shapes = sys.argv[3] if len(sys.argv) > 3 else ("1:normal,2:normal,3:normal,4:normal,5:normal,8:normal,12:normal,16:normal,"
                                               "24:normal,32:normal,33:normal,48:normal,64:normal,96:normal,128:normal,"
                                               "128:skewed,129:normal,192:normal,256:normal,256:skewed,257:normal,"
                                               "300:normal,384:normal,512:normal,600:normal,1100:normal,16:skewed,1:skewed")
weights = H.local_weights()
mod = H.load_module(cand)
t0 = time.time()
state = mod.prepare({k: v.clone() for k, v in weights.items()})
torch.cuda.synchronize()
print(f"prepare {time.time() - t0:.1f}s mode={state.get('mode')} table_pdl={ {b: c[4] for b, c in state['table'].items()} }", flush=True)
flush = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda")
sink = torch.empty(1, dtype=torch.float32, device="cuda")
bad = 0
for item in shapes.split(","):
    bs, dist = item.split(":")
    bs = int(bs)
    d0 = reference.generate_input(bs, "ep8", seed=7000 + bs, dist=dist)
    static = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d0.items()}
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            mod.kernel_fn(static, state)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = mod.kernel_fn(static, state)
    ok_n = 0
    msgs = []
    for r in range(reps):
        d = reference.generate_input(bs, "ep8", seed=123457 + 7919 * r + bs, dist=dist)
        for k in ("hidden_states", "topk_ids", "topk_weights"):
            static[k].copy_(d[k])
        sink = flush.sum()   # cold L2 (reads 256 MB)
        g.replay()
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(d, out, weights)
        ok_n += ok
        if not ok and len(msgs) < 2:
            msgs.append(msg)
    bad += ok_n != reps
    print(f"bs{bs} {dist}: {ok_n}/{reps} pass {' '.join(msgs)} rdy={int(state['rdy'].abs().sum()) if 'rdy' in state else '-'}", flush=True)
    del g, out
print("ALL OK" if bad == 0 else f"FAILED {bad} shapes")
sys.exit(0 if bad == 0 else 1)
