"""compute-sanitizer driver for lzx: every variant x S x evict on a 512x2048 matrix with many exceptions, m in
{1,3,8,9,16,17,32,33}. usage: dev/gpurun compute-sanitizer --tool racecheck .venv-judge/bin/python dev/r9/san_lzx.py"""
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ns = {"torch": torch, "time": time, "os": os, "math": math}
for f in ("lzk_core_final.py", "lzx_core.py"):
    exec(compile(open(os.path.join(HERE, f)).read(), f, "exec"), ns)
assert ns["_lzk_build"]() is not None and ns["_lzx_build"]() is not None
ns["LZX_SMEM_MAX"] = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
g = torch.Generator(device="cuda").manual_seed(1)
n, k = 512, 2048
w = (torch.randn((n, k), generator=g, device="cuda") / 45).to(torch.bfloat16)
for rb in range(n // 16):
    cnt = [56, 0, 17, 40, 1, 58, 5, 33][rb % 8]
    rr = torch.randint(16, (cnt,), generator=g, device="cuda") + rb * 16
    cc = torch.randperm(k, generator=g, device="cuda")[:cnt]
    w[rr, cc] = 0
enc, why = ns["_lzk_encode"](w, max_rate=1.0)
assert enc is not None, why
assert ns["_lzk_verify"](w, enc) is None
nbad = nrun = 0
SEL = [int(v) for v in os.environ["LZX_SAN_VARS"].split(",")] if os.environ.get("LZX_SAN_VARS") else None
MS = [int(v) for v in os.environ["LZX_SAN_M"].split(",")] if os.environ.get("LZX_SAN_M") else (1, 3, 8, 9, 16, 17, 32, 33, 64, 100, 128)
for m in MS:
    x = torch.randn((m, k), generator=g, device="cuda").to(torch.bfloat16)
    ref = x.double() @ w.double().T
    for var in (SEL or ns["LZX_VARS"]):
        for s in (1, 2, 4, 8):
            for ev in (0, 1):
                cfg = (var, s, ev, 0)
                if not ns["_lzx_ok"](m, n, k, cfg):
                    continue
                o = ns["_lzx_run"](cfg, x, enc, n)
                torch.cuda.synchronize()
                nrun += 1
                err = float((o.double() - ref).norm() / ref.norm())
                if not err < 4e-3:
                    nbad += 1
                    print("BAD", m, cfg, err)
print(f"[san] exceptions {enc['nexc']} max/blk {enc['maxblk']}; {nrun} launches, {nbad} bad")
