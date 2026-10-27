"""Judge-like replays (review): per (bs, routing) capture kernel_fn ONCE on static buffers, then for N fresh inputs:
copy into the static buffers, cold L2 (read a 256 MB buffer), replay, reference check of every replay, and check the
DF counters are back to 0 after every replay.
routings: normal / skewed (reference.generate_input), hot1 (slot 0 of every token -> local expert 0, rest non-local),
hot4 (slots 0-3 -> local experts 0-3), all8 (every token -> local experts 0-7), sparse1 (one token has 1 local pair),
nolocal (no local pair: output must be exactly 0), dup (slots 0 and 1 the same local expert: duplicates).
usage: python jl_rev.py <cand.py> <reps> bs:dist,..."""
import os, sys, time
import torch
PROB = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16"
sys.path.insert(0, PROB)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_local as H
import reference


from routings import make_input


cand, reps = sys.argv[1], int(sys.argv[2])
shapes = sys.argv[3]
weights = H.local_weights()
mod = H.load_module(cand)
mod.VERBOSE = bool(int(os.environ.get("REV_VERBOSE", "0")))
t0 = time.time()
state = mod.prepare({k: v.clone() for k, v in weights.items()})
torch.cuda.synchronize()
print(f"prepare {time.time() - t0:.1f}s mode={state.get('mode')} table_pdl={ {b: c[4] for b, c in state['table'].items()} } "
      f"table==DEFAULTS-derived: {all(state['table'][b][4] == mod.DEFAULTS[b][4] for b in mod.DEFAULTS)}", flush=True)
flush = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda")
bad = 0
for item in shapes.split(","):
    bs, dist = item.split(":")
    bs = int(bs)
    d0 = make_input(bs, dist, 7000 + bs)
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
    ok_n, rdy_bad = 0, 0
    msgs = []
    for r in range(reps):
        d = make_input(bs, dist, 123457 + 7919 * r + bs)
        for k in ("hidden_states", "topk_ids", "topk_weights"):
            static[k].copy_(d[k])
        sink = flush.sum()   # cold L2
        g.replay()
        torch.cuda.synchronize()
        if dist == "nolocal":
            ok, msg = bool((out.float() == 0).all()), "nonzero output"
        else:
            ok, msg = reference.check_implementation(d, out, weights)
        ok_n += bool(ok)
        rdy_bad += int(state["rdy"].abs().sum()) != 0
        if not ok and len(msgs) < 2:
            msgs.append(str(msg)[:200])
    bad += (ok_n != reps) or rdy_bad
    print(f"bs{bs} {dist}: {ok_n}/{reps} pass, rdy!=0 after {rdy_bad} replays {' '.join(msgs)}", flush=True)
    del g, out
print("ALL OK" if bad == 0 else f"FAILED {bad} shapes", flush=True)
