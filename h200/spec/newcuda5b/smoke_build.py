#!/usr/bin/env python3
"""NEWCUDA_5b smoke: compile every extension of a patched COPY for sm_90a, with no GPU launch.

Compile-only, so it runs on a CPU lane / GPU-less box (`OKC_NOLOCK=1 dev/gpurun ...`). It builds the same
load_inline extensions the candidate builds itself, with the capability faked to (9, 0) and TORCH_CUDA_ARCH_LIST=9.0a,
so a broken -DOKC_NP5B_* guard, a bad attribute name or a mismatched attr array fails here instead of on the box.

Covered for the decode copy: ATT7 (spread S1 + attention carveout), the MoE extension (carveout), the bf16 dense
projection TU (spread S2/S3 + four carveout blocks) and the qbig tuner TU (spread S4 + carveout).
Covered for the attention copy: the attention TU (spread S1 + carveout).
NOT covered: the `olayer_*` extension (its only edit is an extension-name suffix), which needs a real H200 prepare
to choose a valid config; and the `okc_attn_v298*` builder in the decode copy, which is dead code there
(`_build`/`_module` reference CUDA_SRC/CPP_SRC, which the submitted file does not define).

usage: python3 h200/spec/newcuda5b/smoke_build.py h200/spec/newcuda5b/patched/dec5b.py [--out /tmp/nc5b_smoke]
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--out", default="/tmp/nc5b_smoke")
    ap.add_argument("--spread", default="1")
    ap.add_argument("--carv", default="0")
    a = ap.parse_args()
    os.environ["TORCH_EXTENSIONS_DIR"] = os.path.join(a.out, "ext")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    os.environ["NP5B_SPREAD"] = a.spread          # exercise the patched branches, not the inert ones
    os.environ["NP5B_CARV"] = a.carv
    os.environ["NP5B_TAG"] = f"smoke{a.spread}_{a.carv}"
    os.environ.setdefault("MAX_JOBS", "8")
    import torch

    torch.cuda.get_device_capability = lambda *args, **kw: (9, 0)   # build for the judge's arch, not this host's
    spec = importlib.util.spec_from_file_location("smoke_mod", a.cand)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print(f"smoke {a.cand} spread={a.spread} carv={a.carv} "
          f"(faked capability {torch.cuda.get_device_capability()})", flush=True)

    jobs = []
    if hasattr(mod, "_att7"):
        jobs.append(("att7", mod._att7))
    if hasattr(mod, "bfp__get_ext"):
        jobs.append(("bfp(gemm/wide/sk2/gq)", mod.bfp__get_ext))
    if hasattr(mod, "_moe"):
        if hasattr(mod, "_MA_SFX_IF_PRMT"):
            mod._MA_SFX = mod._MA_SFX_IF_PRMT
        jobs.append(("moe(main)", lambda: mod._moe(None)))
    if hasattr(mod, "tt_v14_qkv_build_qkv"):
        jobs.append(("qbig(tuner)", lambda: mod.tt_v14_qkv_build_qkv(mod.tt_v14_qkv_EXPERIMENT_CONFIGS, False)))
    if hasattr(mod, "_build") and not hasattr(mod, "_att7"):
        jobs.append(("attention", mod._build))
    if not jobs:
        raise SystemExit("no builder found on the module")
    for name, fn in jobs:
        t0 = time.time()
        fn()
        print(f"  BUILT {name} {time.time() - t0:.0f}s", flush=True)
    print("SMOKE BUILD OK", flush=True)


if __name__ == "__main__":
    main()
