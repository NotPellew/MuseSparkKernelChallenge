"""Run a glt candidate's CUTLASS GEMMs (every pick) at several T, eager, for compute-sanitizer; checks each output.
usage: python3 san_glt.py <cand.py>"""
import importlib.util
import sys

import torch

spec = importlib.util.spec_from_file_location("glt_cand", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._glt_build()
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(5)
st = {"nsm": torch.cuda.get_device_properties(dev).multi_processor_count, "qkv": torch.zeros(1, device=dev),
      "pr": (torch.randn(4608, 8192, generator=g, device=dev) * 0.02).to(torch.bfloat16),
      "unpool": (torch.randn(8192, 4096, generator=g, device=dev) * 0.02).to(torch.bfloat16),
      "o": (torch.randn(8192, 1024, generator=g, device=dev) * 0.02).to(torch.bfloat16)}
need = 256
for (tb, name), p in mod.GLT_PICK.items():
    w = st[mod._GLT_LAYER[name]]
    for T in (33, 65, 128, 200, 256):
        if mod._bucket(T) == tb:
            need = max(need, mod._glt_ext.ws(p[0], name == "pr", T, w.shape[0], w.shape[1], p[1], p[2], p[3], p[4], st["nsm"], p[5]))
st["glt_ws"] = torch.zeros(need, device=dev, dtype=torch.uint8)
bad = 0
for (tb, name), p in sorted(mod.GLT_PICK.items()):
    w = st[mod._GLT_LAYER[name]]
    for T in (33, 65, 128, 200, 256):
        if mod._bucket(T) != tb:
            continue
        x = (torch.randn(T, w.shape[1], generator=g, device=dev) * 0.5).to(torch.bfloat16)
        for _ in range(2):
            out = mod._glt_run(st, name, x, w, T, p)
        torch.cuda.synchronize()
        ref = x.double() @ w.double().T
        rel = float((out.double() - ref).norm() / ref.norm())
        ok = rel < mod.GLT_TOL
        bad += not ok
        print(f"SAN {name} T={T} pick {p} rel {rel:.2e} {'ok' if ok else 'BAD'}", flush=True)
print(f"SAN GLT DONE bad={bad}", flush=True)
