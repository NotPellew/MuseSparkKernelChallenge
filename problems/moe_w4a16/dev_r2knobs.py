"""Local check of every round-2 knob path (correctness only, sm_120): for each table bucket's choice and every
knob setting below, run the fused path eagerly and under CUDA-graph replay and check with reference.check_implementation.
usage: flock /tmp/okc_gpu.lock python dev_r2knobs.py <cand.py> [--quick]"""
import sys, time, itertools
import torch
import harness_local as H
import reference

cand = sys.argv[1]
quick = "--quick" in sys.argv
weights = H.local_weights()
mod = H.load_module(cand)
mod.TUNE = False
t0 = time.time()
state = mod.prepare({k: v.clone() for k, v in weights.items()})
torch.cuda.synchronize()
print(f"prepare {time.time()-t0:.1f}s mode={state['mode']}", flush=True)
assert state["mode"] == "fused"
KN = [(0, 0, 0, 0, 0, 0, 0, 0, 0),         # x1 x2 pf1 pf2 pm ev1 ev2 w2kb w2when
      (0, 0, 2, 4, 1, 1, 1, 16384, 0),
      (0, 0, 4, 1, 0, 2, 1, 32768, 2),
      (0, 0, 8, 8, 1, 0, 2, 49152, 1),
      (0, 0, 1, 2, 0, 1, 0, 8192, 1)]
shapes = [(1, "normal"), (4, "normal"), (8, "normal"), (16, "normal"), (33, "normal"), (128, "skewed"), (128, "normal"),
          (256, "normal"), (257, "normal"), (64, "normal"), (512, "normal")]
if quick:
    shapes = [(1, "normal"), (16, "normal"), (128, "skewed"), (257, "normal")]
ok_all = True
table0 = dict(state["table"])
for bs, dist in shapes:
    data = reference.generate_input(bs, "ep8", seed=777 + bs, dist=dist)
    ref = reference.ref_kernel(data, weights)
    b = min(mod.BUCKETS, key=lambda c: (abs(__import__('math').log(c) - __import__('math').log(max(bs, 1))), c))
    for kn in KN:
        for bucket_choice in set([b, 1, 256]) if not quick else [b]:
            ch = table0[bucket_choice][:5] + kn
            state["table"] = {k: ch for k in table0}
            out = mod.kernel_fn(data, state)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, out, weights)
            # graph replay
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                mod.kernel_fn(data, state)
            torch.cuda.current_stream().wait_stream(s)
            with torch.cuda.graph(g):
                og = mod.kernel_fn(data, state)
            g.replay(); torch.cuda.synchronize()
            okg = bool((og == out).all())
            ok_all &= ok and okg
            if not (ok and okg) or kn == KN[0]:
                print(f"bs={bs:<4}{dist:<7} cfg-of-bucket {bucket_choice:<4} kn={kn} {'PASS' if ok else 'FAIL'} graph={'same' if okg else 'DIFF'} {msg}", flush=True)
            del g
    state["table"] = table0
print("ALL OK" if ok_all else "SOME FAILED", f"{time.time()-t0:.0f}s")
sys.exit(0 if ok_all else 1)
