import importlib.util, subprocess, sys, os
import torch
from torch.utils import cpp_extension as ce
spec = importlib.util.spec_from_file_location("m", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
src = "#include <torch/types.h>\n#include <cuda.h>\n#include <cuda_runtime.h>\n" + m.CUDA_SRC
open("/tmp/x/cuda.cu", "w").write(src)
defs = ["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_MRND=1", "-DOKC_DQ7=1", "-DOKC_NS=3", "-DOKC_NSF=3"]
incs = [f"-I{p}" for p in ce.include_paths(device_type="cuda")] + ["-I/usr/include/python3.12"]
base = ["/usr/local/cuda/bin/nvcc", "-std=c++20", "--expt-relaxed-constexpr", "-DTORCH_API_INCLUDE_EXTENSION_H",
        "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__", "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-D__CUDA_NO_HALF2_OPERATORS__", "-O3", *defs, *incs]
for mode, extra in (("device-only -cubin (dev/tools/preflight.py)", ["-cubin", "-arch=sm_90a", "-o", "/tmp/x/a.cubin"]),
                    ("full -c host+device (load_inline)", ["-c", "-gencode=arch=compute_90a,code=sm_90a", "--compiler-options", "-fPIC", "-o", "/tmp/x/a.o"])):
    r = subprocess.run(base + extra + ["/tmp/x/cuda.cu"], capture_output=True, text=True)
    err = [ln for ln in (r.stdout + r.stderr).splitlines() if "error" in ln]
    print(f"{mode}: rc {r.returncode}; {err[:2]}", flush=True)
