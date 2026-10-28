"""The gld candidate's discarding glue kernels alone (no prepare, no other kernels): _boundary1 and _route at
T 33 / 128 / 256, discards on vs off on identical inputs; outputs must be bitwise equal (discard changes no value).
For compute-sanitizer memcheck / synccheck with a short timeout.  usage: python3 san_gld_glue.py <cand.py>"""
import importlib.util
import sys

import torch

spec = importlib.util.spec_from_file_location("gld_cand", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(11)
bad = 0
for T in (33, 128, 256):
    res = {}
    for disc in (False, True):
        torch.manual_seed(0)
        Po = (torch.randn(T, 8192, generator=torch.Generator(device=dev).manual_seed(T), device=dev)).to(torch.bfloat16)
        stream = torch.randn(T, 8192, generator=torch.Generator(device=dev).manual_seed(T + 1), device=dev)
        gate = (torch.randn(8192, generator=torch.Generator(device=dev).manual_seed(T + 2), device=dev) * 0.1).to(torch.bfloat16)
        s1 = torch.empty(T, 8192, device=dev)
        h = torch.empty(T, 8192, device=dev, dtype=torch.bfloat16)
        kw1 = {"S1EL": disc and mod.GLD_S1EL} if hasattr(mod, "GLD_S1EL") else {}   # hw2: the D3 path is gone
        mod._boundary1[(T,)](Po.view(1, T, 8192), 1, T, stream, gate, gate, gate, s1, h, num_warps=16, USE_PDL=False,
                             DISC=disc, PLINE=64, **kw1)
        Pp = torch.randn(1, T, 4608, generator=torch.Generator(device=dev).manual_seed(T + 3), device=dev)
        bias = torch.randn(256, generator=torch.Generator(device=dev).manual_seed(T + 4), device=dev) * 0.01
        ids = torch.empty(T, 8, device=dev, dtype=torch.int32)
        lids = torch.empty(T, 8, device=dev, dtype=torch.int32)
        wts = torch.empty(T, 8, device=dev)
        xm = torch.empty(T, 4096, device=dev, dtype=torch.bfloat16)
        ls = torch.zeros(1, device=dev, dtype=torch.int32)
        kw2 = {"H": h, "DISCH": disc and mod.GLD_RH} if hasattr(mod, "GLD_RH") else {}   # hw2: no h discard
        mod._route[(T,)](Pp, 1, T, bias, gate, ids, wts, xm, ls, lids, PERMUTED=True, num_warps=8, USE_PDL=False,
                         DISC=disc and mod.GLD_RP, **kw2)
        torch.cuda.synchronize()
        res[disc] = (s1.clone(), h.clone(), ids.clone(), wts.clone(), xm.clone())
    same = all(torch.equal(a, b) for a, b in zip(res[False], res[True]))
    bad += not same
    print(f"SAN T={T} discard vs plain bitwise equal: {same}", flush=True)
print(f"SAN GLD GLUE DONE bad={bad}", flush=True)
