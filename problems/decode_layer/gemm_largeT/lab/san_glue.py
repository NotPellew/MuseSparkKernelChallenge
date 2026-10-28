"""kernel_fn of a gld candidate, eager, on verify-sized cases (T 33 / 128 / 256), each called twice and checked
against the reference: for compute-sanitizer memcheck of the discarding glue / MoE kernels.
usage: python3 san_glue.py <cand.py>"""
import os
import sys

import torch

LAYER = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
sys.path.insert(0, LAYER)
import local_check as lc  # noqa: E402
import reference  # noqa: E402

mod = lc.load_module(sys.argv[1])
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = mod.prepare(weights)
bad = 0
for i, text in enumerate(("batch 33, ctx 4000, layer sliding, page 1",
                          "batch 16, ctx 4000, layer sliding, q_len 8, page 1",
                          "batch 32, ctx 4000, layer full, q_len 8, page 1")):
    case = lc.parse_case(text, 777 + i)
    for rep in range(2):
        ok, msg = lc.check(mod, state, case, weights)
        bad += not ok
        print(f"SAN {text} rep {rep}: {'ok' if ok else 'BAD ' + str(msg)[:160]}", flush=True)
print(f"SAN GLUE DONE bad={bad}", flush=True)
