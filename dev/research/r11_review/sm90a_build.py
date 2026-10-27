import importlib.util
import os
import sys

import torch
from torch.utils.cpp_extension import load_inline

root = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
problem = os.path.join(root, "problems/moe_w4a16")
sys.path.insert(0, problem)
spec = importlib.util.spec_from_file_location("cand_r11_f3", os.path.join(problem, "cand_r11_f3.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
outdir = os.path.join(root, "dev/research/r11_review/sm90a")
os.makedirs(outdir, exist_ok=True)
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
src = mod.build_source(mod.VARIANTS, mod.MVARIANTS, mod.FEATURES)
src += "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + mod.PYBIND + "\n}\n"
load_inline(
    name="kimi_r11_f3_sm90a",
    build_directory=outdir,
    cpp_sources="",
    cuda_sources=src,
    extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a",
                       "--expt-relaxed-constexpr", "-lineinfo"],
    extra_cflags=["-O3"],
    verbose=False,
)
print(os.path.join(outdir, "kimi_r11_f3_sm90a.so"), flush=True)
