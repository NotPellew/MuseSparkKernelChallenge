"""compute-sanitizer driver for cand_v2bw4.py (0567: full local_check prepare under the sanitizer did not finish in
900 s even with a filter that matched no kernel). Same prepare, minus the parts that do not touch the T <= 16 RR path:
the warm-up over every tuned T, the attention plan self-test, the v18 (o / unpooler) and gld (T > 32) deadline-admitted
GEMM preparation. prepare's own pooler / MoE / RR checks still run (RR check: T 1 / 3 / 8 / 12 / 16, eager), then
eager kernel_fn + reference check on the given cases. Phase times are printed so a slow phase shows in the log.

usage: compute-sanitizer --tool synccheck --kernel-name kns=sk2_kernel python3 san_w4.py <cand.py> "<case>;<case>"
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import local_check as lc  # noqa: E402
import reference  # noqa: E402

t0 = time.time()
mod = lc.load_module(sys.argv[1])
for fn in ("_np_warm", "_np_attn_selftest", "_np2_v18_prepare", "_gld_lt_prepare"):
    setattr(mod, fn, lambda *a, **k: None)
print(f"SAN loaded {time.time() - t0:.0f}s", flush=True)
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = mod.prepare({k: v.clone() for k, v in weights.items()})
print(f"SAN prepared {time.time() - t0:.0f}s np_rr_ok {state.get('np_rr_ok')}", flush=True)
import torch  # noqa: E402
torch.cuda.synchronize()
torch.cuda.profiler.start()   # nsys --capture-range=cudaProfilerApi: the census sees only the cases, not prepare's checks
for i, text in enumerate(sys.argv[2].split(";")):
    case = lc.parse_case(text, 77 + i)
    state["np_rr_last"] = False
    ok, msg = lc.check(mod, state, case, weights)
    print(f"{'PASS' if ok else 'FAIL'} rr={state.get('np_rr_last')} [{time.time() - t0:.0f}s] {text}: {msg[:100]}",
          flush=True)
torch.cuda.synchronize()
torch.cuda.profiler.stop()
print(f"SAN DONE {time.time() - t0:.0f}s", flush=True)
