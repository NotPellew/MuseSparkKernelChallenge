"""Compile-only check for the k-ring / k-cachehint lab copies on the local (sm_120) box.

The lab files' own build functions run with torch.cuda.get_device_capability patched to (9, 0), so nvcc/ptxas target
sm_90a exactly as on the H200 judge box (only the toolkit differs: local 13.4, judge 13.0). Nothing is launched, so
no sm_90a instruction ever reaches the local sm_120 device.

usage: OKC_MEM=12G OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python h200/spec/k-ring/compile_sm90_lab.py \
           h200/spec/k-ring/vj_attn_stage_lab.py [--stage 3]
"""
import importlib.util
import os
import pathlib
import sys
import time

path = pathlib.Path(sys.argv[1]).resolve()
stage = None
if "--stage" in sys.argv:
    stage = sys.argv[sys.argv.index("--stage") + 1]
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"/tmp/spec_sm90/ext_{path.stem}_{stage or 'x'}")
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
os.environ.setdefault("MAX_JOBS", "8")
if stage is not None:
    os.environ["OKC_ST_FORCE"] = stage

import torch  # noqa: E402
import torch.utils.cpp_extension as ce  # noqa: E402

torch.cuda.get_device_capability = lambda *a, **k: (9, 0)
_orig = ce.load_inline


def _li(*a, **k):
    k.setdefault("extra_cuda_cflags", [])
    k["extra_cuda_cflags"] = list(k["extra_cuda_cflags"]) + ["-Xptxas", "-v"]
    k["verbose"] = True
    t0 = time.time()
    print(f"==== build {k.get('name')}", flush=True)
    m = _orig(*a, **k)
    print(f"==== built {k.get('name')} in {time.time() - t0:.1f}s", flush=True)
    return m


ce.load_inline = _li
spec = importlib.util.spec_from_file_location("lab", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if hasattr(mod, "load_inline"):
    mod.load_inline = _li

if hasattr(mod, "_build"):
    try:
        mod._build(stage=int(stage or 0))     # k-ring lab copy: build-time ring depth
    except TypeError:
        mod._build()
    print("COMPILE OK (attention-style _build)", path.name, "stage", stage, flush=True)
elif hasattr(mod, "_get_ext"):
    mod._get_ext()
    print("COMPILE OK (bf16-style _get_ext)", path.name, flush=True)
else:
    print("no known build entry point", flush=True)
    sys.exit(2)
