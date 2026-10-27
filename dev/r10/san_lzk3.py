"""compute-sanitizer driver for lzk: every variant x S x evict on a small matrix with many exceptions, m in {1,3,8,9,16,17,32}.

usage: dev/gpurun compute-sanitizer --tool racecheck .venv-judge/bin/python dev/r7/san_lzk.py
"""
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ns = {"torch": torch, "time": time, "os": os, "math": math}
CORE = os.environ.get("LZK_CORE", "lzk_core.py")
exec(compile(open(os.path.join(HERE, CORE)).read(), CORE, "exec"), ns)
assert ns["_lzk_build"]() is not None
g = torch.Generator(device="cuda").manual_seed(1)
n, k = 128, 2048
w = (torch.randn((n, k), generator=g, device="cuda") / 45).to(torch.bfloat16)
for rb in range(n // 16):
    cnt = [56, 0, 17, 40, 1, 58, 5, 33][rb]
    rr = torch.randint(16, (cnt,), generator=g, device="cuda") + rb * 16
    cc = torch.randperm(k, generator=g, device="cuda")[:cnt]
    w[rr, cc] = 0
enc, why = ns["_lzk_encode"](w, max_rate=1.0)
assert enc is not None, why
assert ns["_lzk_verify"](w, enc) is None
ns.get("_lzk_build_events", lambda w_, e_: e_)(w, enc)
print("[san] event lists", sorted(enc.get("ev", {})))
nbad = 0
for m in (1, 3, 8, 9, 16, 17, 32):
    x = torch.randn((m, k), generator=g, device="cuda").to(torch.bfloat16)
    ref = x.double() @ w.double().T
    sel = os.environ.get("LZK_SAN_VARS")
    vs = [int(v) for v in sel.split(",")] if sel else list(ns["LZK_VARS"])
    for var in [v for v in vs if v not in (13, 45)]:  # 13, 45: smem above the 5070 Ti per-block limit
        for s in (1, 2, 3, 4, 6, 8):
            for ev in (0, 1):
                cfg = (var, s, ev, 0)
                if not ns["_lzk_ok"](m, n, k, cfg):
                    continue
                try:
                    o = ns["_lzk_run"](cfg, x, enc, n)
                    torch.cuda.synchronize()
                except RuntimeError as e:
                    if "cuda error 1" in str(e):
                        continue
                    raise
                err = float((o.double() - ref).norm() / ref.norm())
                if not err < 4e-3:
                    nbad += 1
                    print("BAD", m, cfg, err)
print(f"[san] exceptions {enc['nexc']} max/blk {enc['maxblk']}; {nbad} bad")
