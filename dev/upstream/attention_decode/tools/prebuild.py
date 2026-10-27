"""CPU-only pre-build of the extensions the tests use, so that the GPU-locked test jobs do not spend lock time compiling.

  OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python -I dev/upstream/attention_decode/tools/prebuild.py [--arch 120] [--board]

Builds (a) this package's extension exactly as muse_attn.build.extension() would on a device of that arch and (b) with
--board the board file's two combined modules (M1 = C1 + SL + WV, M2 = WV8 + WV9 + merge_t) with the board's names / flags,
so that importing the board file later only loads them. No CUDA context is created (get_device_capability is pinned).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import os
import sys

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--arch", default="120", help="compute capability without the dot (default: the local RTX 5070 Ti)")
ap.add_argument("--board", action="store_true")
a = ap.parse_args()
cap = (int(a.arch[:-1]), int(a.arch[-1]))
torch.cuda.get_device_capability = lambda *x, **k: cap  # no CUDA init: the arch is the argument

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PKG)
from muse_attn import build  # noqa: E402

print("package:", end=" ", flush=True)
mod = build.extension()
print(build.info(), flush=True)
if build.extension() is None:
    sys.exit(1)

if a.board:
    from torch.utils.cpp_extension import load_inline

    path = os.path.join(PKG, "..", "..", "..", "problems", "attention_decode", "cand_r10_frozen_e.py")
    S = {}
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            n = node.targets[0].id
            if n.endswith("_CU") or n.endswith("_DECL"):
                try:
                    S[n] = ast.literal_eval(node.value)
                except Exception:  # noqa: BLE001
                    pass
    arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] == 9 else "")
    flags = ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([] if cap[0] == 9 else ["-DWV_EMU", "-DWV_STAGES=3"])
    for nm, decl, cu, fns in (
            ("ad_m1", S["_C1_DECL"] + "\n" + S["_SL_DECL"] + "\n" + S["_WV_DECL"], S["_C1_CU"] + "\n" + S["_SL_CU"] + "\n" + S["_WV_CU"],
             ["c1_launch", "sl_launch", "sl_clusters", "wv_launch"]),
            ("ad_m2", S["_WV8_DECL"] + "\n" + S["_WV9_DECL"] + "\n" + S["_MT_DECL"], S["_WV8_CU"] + "\n" + S["_WV9_CU"] + "\n" + S["_MT_CU"],
             ["wv_launch", "wv9_launch", "wv9_cfgs", "wv9m_launch"])):
        tag = hashlib.sha1((cu + arch).encode()).hexdigest()[:12]
        load_inline(name=f"{nm}_{tag}", cpp_sources=decl, cuda_sources=cu, functions=fns, extra_cuda_cflags=flags, verbose=False)
        print("board", nm, tag, flush=True)
