"""CPU-only dry run of lab_tail.py with stubbed GPU timing (checks the control flow / output format, not performance)."""
import os, random, sys, time
import torch
import torch.nn.functional as F

ns = {"torch": torch, "F": F, "time": time}
SCORED_M = (1, 8, 16, 32, 128, 256)
R11_OURS = {"o": ((1, 64),)}
ns.update(SCORED_M=SCORED_M, R11_OURS=R11_OURS)
random.seed(1)
ns["_graph_time"] = lambda fn, flush, reps: (fn(), 20.0 + random.random())[1]
ns["_n_for"] = lambda layer, m, n_full: 1024 if layer == "unpooler" and m <= 8 else n_full
ns["_kernel_fn_r10"] = lambda data, state: F.linear(data["x"], state[data["config"]["layer"]][: data["config"]["n"]]) \
    if data["config"]["layer"] != "router" else torch.zeros(1)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab_tail.py")).read()
src = src.replace("512 * 2**20 // 4", "1024")  # tiny flush buffer on CPU
ns["prepare"] = lambda w: {"pooler": torch.zeros(64, 32, dtype=torch.bfloat16), "unpooler": torch.zeros(2048, 32, dtype=torch.bfloat16),
                           "qkv_gate": torch.zeros(64, 32, dtype=torch.bfloat16), "o": torch.zeros(64, 32, dtype=torch.bfloat16),
                           "router": torch.zeros(4, 32), "router_hi_t": torch.zeros(32, 4, dtype=torch.bfloat16),
                           "router_lo_t": torch.zeros(32, 4, dtype=torch.bfloat16)}
exec(compile(src, "lab_tail", "exec"), ns)
ns["LAB_M"][:] = ns["LAB_M"][:30]
ns["LAB_ROUTER_M"] = (2, 9)
ns["_lab_router_ref"] = lambda x, s: torch.zeros(1)
# tiny widths: patch k via state shapes (weights k=32) -- router path uses 8192 in the source, so shrink it
ns["_lab_run"].__globals__["torch"] = torch
w = {"router": torch.zeros(4, 32)}
import types
st = ns["prepare"](w)
# run only the dense part + printing: router rows use k=8192 (CPU ok, tiny m)
t0 = time.time()
ns["_lab_run"](st, w, time.time())
print("LAB DRY RUN OK", round(time.time() - t0, 2), "s")
