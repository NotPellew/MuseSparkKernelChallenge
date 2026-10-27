"""_pre_kernel_r vs _pre_kernel: q8 and the new cache rows must be bit-identical (same math, same order).
usage: python r10/test_pre_r.py <cand_with_pre_r.py>"""
import importlib.util
import sys

import torch

sys.path.insert(0, ".")
import reference  # noqa: E402  (local testing only)
from harness_ad import parse  # noqa: E402

s = importlib.util.spec_from_file_location("c", sys.argv[1])
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
bad = 0
for i, sh in enumerate(["batch 32, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8",
                        "batch 1, ctx 80000, heads tp8, layer sliding, page 1, q_len 8",
                        "batch 16, ctx 3000, heads tp8, layer sliding, page 16, q_len 4, kv_scale 0.015625",
                        "batch 3, ctx 100000, heads tp8, layer sliding, page 64, spread mixed, q_len 7",
                        "batch 32, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8",
                        "batch 2, ctx 1000, heads tp8, layer full, page 64, q_len 8, kv_scale 0.015625"]):
    d = reference.generate_input(seed=40 + i, **parse(sh))
    d2 = dict(d)
    d2["k_cache"], d2["v_cache"] = d["k_cache"].clone(), d["v_cache"].clone()
    a = m._pre(d)
    b = m._pre_r(d2)
    torch.cuda.synchronize()
    loc = d["cache_loc"]
    same = (torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            and torch.equal(d["k_cache"].view(-1, 128)[loc].view(torch.uint8), d2["k_cache"].view(-1, 128)[loc].view(torch.uint8))
            and torch.equal(d["v_cache"].view(-1, 128)[loc].view(torch.uint8), d2["v_cache"].view(-1, 128)[loc].view(torch.uint8))
            and torch.equal(d["k_cache"].view(torch.uint8), d2["k_cache"].view(torch.uint8)))
    bad += not same
    print("IDENTICAL" if same else "DIFF", sh, flush=True)
print("ALL IDENTICAL" if not bad else f"{bad} DIFF")
