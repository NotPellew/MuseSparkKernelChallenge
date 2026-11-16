#!/usr/bin/env python3
"""v28 cap evidence (outside the packet; read-only on the trees): cold nvcc build times on this PC, for sm_90a (the H200's
target), of (a) the patch's WGS module (box warm-up builds it: 55.7 s on the H200, raw_results/01_warm of
m0e_20261114T203045Z) and (b) the stock path's one JIT module, moe_wna16_marlin(bf16, is_ep, no bias, ...), the module v28's
jit stage recorded (args ['moe_wna16_marlin', 'bf16_t', 'true', 'false', 'false', 'false', 'false']). Each part runs in a fresh
process with a fresh, empty cache directory, inside the judge image, pinned (docker --cpuset-cpus=6,7,14,15).
  run with python3 (not -I: -I ignores PYTHONPATH)
  --part wgs    (PYTHONPATH = the patched tree's python)  TORCH_EXTENSIONS_DIR=<fresh>
  --part marlin (PYTHONPATH = the stock tree's python)    SGLANG_JIT_CACHE_DIR=<fresh>; arch overridden to 9.0 (sm_90a)
Prints one JSON line: {"part", "seconds", "ok", "error"}."""
import argparse
import json
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--part", choices=("wgs", "marlin"), required=True)
a = ap.parse_args()
out = {"part": a.part, "ok": False}
t0 = time.time()
try:
    import torch

    if a.part == "wgs":
        torch.cuda.get_device_capability = lambda *x: (9, 0)   # build.py derives the target from it: sm_90a, as on the H200
        import sglang.srt.layers.moe.muse_spark_wgs.build as b

        t0 = time.time()
        b._ext(("-DWGS_PRMT_SCALES=1", "-DWGS_SC6_SCALES=1"))   # the H200 warm-up's defines (stage_warm.json)
    else:
        from sglang.kernels.jit.utils.arch import override_jit_cuda_arch
        from sglang.kernels.ops.moe.moe_wna16_marlin import _jit_moe_wna16_marlin_module

        with override_jit_cuda_arch(9, 0):
            t0 = time.time()
            try:
                _jit_moe_wna16_marlin_module(torch.bfloat16, True, False, False, False, False)
            except Exception as exc:   # a load failure after the build (no sm_90 device here) still times the build
                out["load_error"] = f"{type(exc).__name__}: {exc}"[:300]
    out["ok"] = True
except Exception as exc:  # noqa: BLE001
    out["error"] = f"{type(exc).__name__}: {exc}"[:300]
    out["traceback"] = traceback.format_exc()[-1500:]
out["seconds"] = round(time.time() - t0, 1)
print(json.dumps(out), flush=True)
