"""compute-sanitizer driver (emulation build): one small shape per WV9 config; usage: python r9/racecheck_wv9.py <lab.py>"""
import importlib.util
import sys

import torch

spec = importlib.util.spec_from_file_location("lab", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
dev = torch.device("cuda")
mod = m._wv9_module()
dec = lambda c: (c & 255, (c >> 8) & 15, (c >> 12) & 15, (c >> 16) & 15, c >> 20)
CF = [dec(int(c)) for c in mod.wv9_cfgs()]
for (B, L, sl, ctx, page, ns) in [(2, 8, False, 700, 1, 2), (1, 5, True, 2100, 16, 2)]:
    data = m._synth(B, L, sl, dev, seed=7, ctx=ctx, page=page)
    for c in CF:
        out = m._run_wv9(data, ns, c)
        torch.cuda.synchronize()
        if not (c[4] & 3):
            print(c, m._self_check(data, out, list(range(B)), qf8=True)[0], flush=True)
print("done")
