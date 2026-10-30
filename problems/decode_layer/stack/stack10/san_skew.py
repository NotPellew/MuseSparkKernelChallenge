"""compute-sanitizer driver for the stack10 skew cases (memcheck at T 9 and T 16; README: SKEW_README.md).

The light pattern of np2rr_v2b/san_w4.py: the same prepare minus the warm-up over every tuned T, the attention plan self-test and the
v18 / gld GEMM preparation (prepare's own pooler / MoE / RR / O1 checks still run), then eager kernel_fn + the problem's own check on
the skew cases of skewlib (default weights, reference.WEIGHTS_SEED). Each case is called twice; the second call runs on a fresh copy of
the input after the first has used the scratch buffers. The router's own ids give the routing actually produced (printed).

usage: compute-sanitizer --tool memcheck --kernel-name kns=moe_fused python3 san_skew.py <cand.py> "S9,S16,U16"
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAYER)
sys.path.insert(0, HERE)
import local_check as lc  # noqa: E402
import reference  # noqa: E402
import skewlib  # noqa: E402

t0 = time.time()
mod = lc.load_module(sys.argv[1])
for fn in ("_np_warm", "_np_attn_selftest", "_np2_v18_prepare", "_gld_lt_prepare"):
    setattr(mod, fn, lambda *a, **k: None)
print(f"SAN loaded {time.time() - t0:.0f}s", flush=True)
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = mod.prepare({k: v.clone() for k, v in weights.items()})
print(f"SAN prepared {time.time() - t0:.0f}s np_rr_ok {state.get('np_rr_ok')} o1_ok {state.get('o1_ok')}", flush=True)
import torch  # noqa: E402
torch.cuda.synchronize()
want = sys.argv[2].split(",")
bad = 0
for name, T, same, layer in skewlib.CASES:
    if name not in want:
        continue
    data, info = skewlib.build_case(reference, weights, name, T, same, layer, verbose=False)
    for rep in range(2):
        static = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in data.items()}
        state["np_rr_last"] = False
        state["np_keep_route"] = True
        out = mod.kernel_fn(static, state)
        torch.cuda.synchronize()
        state["np_keep_route"] = False
        ids, _ = state.pop("np_route_last")
        hist = skewlib.local_hist(ids.cpu(), info["local_start"])
        ok, msg = reference.check_implementation(data, reference.collect(static, out), weights)
        peak = int(hist.max())
        good = ok and peak == info["target"]
        bad += not good
        print(f"{'PASS' if good else 'FAIL'} rr={state.get('np_rr_last')} [{time.time() - t0:.0f}s] {name} call {rep}: busiest local expert "
              f"{peak} routes (want {info['target']}), local routes per expert {sorted([int(c) for c in hist.tolist() if c], reverse=True)}, "
              f"MID jobs {skewlib.jobs_mid(hist)}; reference check {'OK' if ok else 'FAIL'}: {msg[:90]}", flush=True)
torch.cuda.synchronize()
print(f"SAN DONE {time.time() - t0:.0f}s fail={bad}", flush=True)
sys.exit(1 if bad else 0)
