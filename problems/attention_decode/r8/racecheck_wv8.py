"""Run one WV8 variant once on a small shape (for compute-sanitizer racecheck / memcheck / synccheck on the local
emulation build). usage: python r8/racecheck_wv8.py <cand.py> <nsplit> <variant> [shape]"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import reference  # noqa: E402
from harness_ad import load_module, parse  # noqa: E402

mod = load_module(sys.argv[1])
ns, var = int(sys.argv[2]), int(sys.argv[3])
shape = sys.argv[4] if len(sys.argv) > 4 else "batch 2, ctx 3000, heads tp8, layer full, page 1, q_len 8, dist coherent"
data = reference.generate_input(seed=5, **parse(shape))
out = mod._run_wv8(data, (ns, var))
torch.cuda.synchronize()
ok, msg = reference.check_implementation(data, reference.collect(data, out))
print("RC", ns, var, shape, ok, msg.split(" [")[0])
