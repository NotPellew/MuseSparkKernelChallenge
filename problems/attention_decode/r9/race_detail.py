"""compute-sanitizer racecheck detail: one config, one tiny shape. usage: python r9/race_detail.py <lab.py> '<cfg tuple>' ns"""
import importlib.util
import sys

import torch

spec = importlib.util.spec_from_file_location("lab", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
c = eval(sys.argv[2])
ns = int(sys.argv[3])
data = m._synth(2, 8, False, torch.device("cuda"), seed=7, ctx=300, page=1)
out = m._run_wv9(data, ns, c)
torch.cuda.synchronize()
print(c, m._self_check(data, out, [0, 1], qf8=True)[0], flush=True)
