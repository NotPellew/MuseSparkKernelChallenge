"""CPU mock of a candidate's ROUTE code (kernel_fn -> _choice -> _run_wv9 / merge plumbing) on many verify shapes:
fake CUDA modules from r10/mock_lab_cpu2.py (they assert argument lists, write the reference output), reference
inputs on the CPU. Prints the chosen route per shape and asserts the output passes the local reference check.
usage: CUDA_VISIBLE_DEVICES= python r10/mock_routes_cpu.py <cand.py>"""
import importlib.util
import sys
import types

import torch

sys.path.insert(0, ".")
import reference  # noqa: E402  (local testing only)
from harness_ad import parse  # noqa: E402

spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
# reuse the fakes
src = open("r10/mock_lab_cpu2.py").read()
fk = src[src.index("FP8 = torch.float8_e4m3fn"):src.index("class _G:")]
g = {"torch": torch, "m": m}
exec(fk, g)
m.torch = types.SimpleNamespace(**{k: getattr(torch, k) for k in dir(torch) if not k.startswith("__")})
m.torch.cuda = types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda *a: (9, 0),
                                     current_device=lambda: 0)
m.torch.device = lambda *a: torch.device("cpu")
SH = [
    "batch 16, ctx 3000, heads tp8, layer full, page 1, spread agentic, q_len 8",
    "batch 32, ctx 2500, heads tp8, layer full, page 1, spread agentic, q_len 8, kv_scale 0.015625",
    "batch 1, ctx 3000, heads tp8, layer full, page 1, q_len 8",
    "batch 2, ctx 3000, heads tp8, layer full, page 1, q_len 8",
    "batch 3, ctx 2000, heads tp8, layer full, page 64, q_len 5",
    "batch 4, ctx 2000, heads tp8, layer full, page 16, spread mixed, q_len 8",
    "batch 5, ctx 2000, heads tp8, layer full, page 1, spread mixed, q_len 7",
    "batch 8, ctx 2000, heads tp8, layer full, page 1, spread agentic, q_len 4",
    "batch 24, ctx 1500, heads tp8, layer full, page 1, spread mixed, q_len 8",
    "batch 33, ctx 1000, heads tp8, layer full, page 1, spread agentic, q_len 8",
    "batch 2, ctx 2000, heads dp, layer full, q_len 8",
    "batch 32, ctx 3000, heads tp8, layer sliding, page 1, spread agentic, q_len 8",
    "batch 24, ctx 3000, heads tp8, layer sliding, page 1, spread agentic, q_len 8",
    "batch 40, ctx 2500, heads tp8, layer sliding, page 16, spread agentic, q_len 6",
    "batch 16, ctx 3000, heads tp8, layer sliding, page 1, spread agentic, q_len 8",
]
bad = 0
for i, sh in enumerate(SH):
    d = reference.generate_input(seed=3 + i, device="cpu", **parse(sh))
    c = m._choice(d["config"], d["page_table"].shape)
    if c[0] in ("wv9",):
        out = m.kernel_fn(d)
        ok, msg = reference.check_implementation(d, reference.collect(d, out))
    else:
        ok, msg = True, "(not a WV9 route: not run)"
    bad += not ok
    print(("PASS" if ok else "FAIL"), m._fmt(c), "|", sh, "|", msg.split(" [")[0])
print("ALL OK" if not bad else f"{bad} FAILED")
