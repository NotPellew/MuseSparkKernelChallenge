"""compute-sanitizer driver: WV9 + merge_t (and wv_merge for comparison) on small shapes (emulation build locally).
usage: python r10/san_mt.py <cand.py>"""
import importlib.util
import sys

import torch

spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
dev = torch.device("cuda")
assert m._M2["mod"] is not None and m._WV9["mod"] is m._M2["mod"], (m._M2["err"],)
for (B, L, ctx, page, ns) in [(8, 8, 900, 1, 8), (3, 5, 700, 16, 4), (12, 8, 500, 1, 16), (2, 3, 1300, 64, 3)]:
    data = m._synth(B, L, False, dev, seed=11, ctx=ctx, page=page)
    for t in ((), ("t",)):
        out = m._run_wv9(data, (ns, (128, 4, 2, 0, 0)) + t)
        torch.cuda.synchronize()
        print(B, L, ctx, page, ns, t, m._self_check(data, out, list(range(B)), qf8=True), flush=True)
# TU (VAR 32) + merge_tu, if the candidate compiles the TU OVL config (F-d): mixed lengths, short contexts, pages
tu = (132, (128, 4, 2, 1, 32), "t")
for (B, L, ctx, page) in [(5, 8, 900, 1), (3, 6, 400, 16), (12, 8, 300, 1), (1, 8, 2000, 64), (32, 4, 150, 1)]:
    data = m._synth(B, L, False, dev, seed=13, ctx=ctx, page=page)
    if not m._wv9_ok(data["config"], tu):
        print("TU not compiled: skipped")
        break
    out = m._run_wv9(data, tu)
    torch.cuda.synchronize()
    print("TU", B, L, ctx, page, m._self_check(data, out, list(range(B)), qf8=True), flush=True)
print("done")
