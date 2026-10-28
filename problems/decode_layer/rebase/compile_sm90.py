"""Compile-only check of a rebase candidate's CUDA extensions for sm_90a on the local (sm_120) box.

The candidate's own build functions run with torch.cuda.get_device_capability patched to (9, 0), so the flags are the
ones the judge uses (only nvcc differs: local 13.4, judge 13.0). Nothing is launched. ptxas -v resource lines and any
'setmaxnreg ignored' warning are printed.

usage: OKC_MEM=12G OKC_NOLOCK=1 dev/gpurun timeout 1800 .venv-judge/bin/python \
         problems/decode_layer/rebase/compile_sm90.py <candidate.py> [att] [moe] [bfp]
"""
import importlib.util
import os
import pathlib
import sys
import time

cand = pathlib.Path(sys.argv[1]).resolve()
which = set(sys.argv[2:]) or {"att", "moe", "bfp"}
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"/tmp/vjx/ext_{cand.stem}")
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
os.environ.setdefault("MAX_JOBS", "4")

import torch  # noqa: E402
import torch.utils.cpp_extension as ce  # noqa: E402

torch.cuda.get_device_capability = lambda *a, **k: (9, 0)
_orig = ce.load_inline


def _li(*a, **k):
    flags = list(k.get("extra_cuda_cflags") or [])
    flags += ["-Xptxas", "-v"]
    k["extra_cuda_cflags"] = flags
    k["verbose"] = True
    t0 = time.time()
    print(f"==== build {k.get('name')}", flush=True)
    m = _orig(*a, **k)
    print(f"==== built {k.get('name')} in {time.time() - t0:.1f}s", flush=True)
    return m


ce.load_inline = _li
spec = importlib.util.spec_from_file_location("cand_mod", cand)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if hasattr(mod, "load_inline"):
    mod.load_inline = _li

if "att" in which:
    mod._att7()
if "moe" in which:
    mod._MA_SFX = mod._MA_SFX_IF_PRMT          # the judge's weights: PRMT-exact scales
    mod._moe_build(mod.MOE_TINY_DEFINES)
    mod._moe_build(mod.MOE_TINY2_DEFINES)
    mod._moe_build(mod.MOE_MID_DEFINES)
    mod._moe_build(mod._main_defines(mod._MA_SFX))
    if "fallback" in which or os.environ.get("NP_FALLBACK"):
        mod._MA_SFX = ()
        mod._moe_build(mod._main_defines(()))
if "bfp" in which:
    mod.bfp__get_ext()
print("COMPILE OK", cand.name, flush=True)
