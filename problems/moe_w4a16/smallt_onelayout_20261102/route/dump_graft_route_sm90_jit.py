"""Compile the decode file's Triton _graft_route for sm_90 (the judge's H200) through Triton's own JIT path, so the
argument specialization (pointer alignment -> tt.divisibility 16, constexprs, num_warps, launch_pdl) is exactly what
the decode call produces. The JIT's target query is redirected to cuda:90 before the first compile; nothing is launched
(warmup only). Dumps PTX, TTGIR, the sm_90a cubin and its SASS. Analysis only.

  OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_MEM=4G dev/gpurun .venv-judge/bin/python -I <this file>
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402
import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.runtime import driver  # noqa: E402

drv = driver.active
drv.get_current_target = lambda: GPUTarget("cuda", 90, 32)   # before any JIT binder is created on this device

import _graft_route_cut as G  # noqa: E402

dev = "cuda"
out = {}
for T in (1, 3):
    pooled = torch.zeros(T, 4096, device=dev, dtype=torch.bfloat16)
    logits = torch.zeros(T, 256, device=dev)
    bias = torch.zeros(256, device=dev)
    gpre = torch.zeros(4096, device=dev, dtype=torch.bfloat16)
    ids = torch.empty(T, 8, dtype=torch.int32, device=dev)
    wts = torch.empty(T, 8, device=dev)
    xm = torch.empty(T, 4096, dtype=torch.bfloat16, device=dev)
    lids = torch.empty(T, 8, dtype=torch.int32, device=dev)
    ls = torch.zeros(1, dtype=torch.int32, device=dev)
    # the decode call: _graft_route[(T, 2)](pooled, logits, logits, bias, g_preexp, ids, wts, xm, local_start, lids,
    #     SPLIT=True, EARLY=_GRAFT_ROUTE_EARLY (False), PACKED=0 (T <= 32), num_warps=1 (T <= 32), launch_pdl=True)
    k = G._graft_route.warmup(pooled, logits, logits, bias, gpre, ids, wts, xm, ls, lids, SPLIT=True, EARLY=False,
                              PACKED=0, num_warps=1, launch_pdl=True, grid=(T, 2))
    out[T] = k
k1, k3 = out[1], out[3]
assert k1.asm["ptx"] == k3.asm["ptx"], "T is not part of the specialization: one binary for every T"
k = k1
print("target", k.metadata.target, "triton", triton.__version__)
for ext in ("ptx", "ttgir"):
    with open(os.path.join(HERE, f"graft_route_sm90jit.{ext}"), "w") as f:
        f.write(k.asm[ext])
cub = os.path.join(HERE, "graft_route_sm90jit.cubin")
with open(cub, "wb") as f:
    f.write(k.asm["cubin"])
nvd = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "nvdisasm")
sass = subprocess.run([nvd, "-c", "-g", cub], capture_output=True, text=True).stdout
with open(os.path.join(HERE, "graft_route_sm90jit.sass"), "w") as f:
    f.write(sass)
print("ptx lines", k.asm["ptx"].count("\n"), "sass lines", sass.count("\n"))
