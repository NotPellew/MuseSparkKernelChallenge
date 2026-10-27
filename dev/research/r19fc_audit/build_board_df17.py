import hashlib
import importlib.util
import os
import pathlib
import subprocess
import sys

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
PROB = ROOT + "/problems/moe_w4a16"
OUT = ROOT + "/dev/research/r19fc_audit/board_df17"
sys.path.insert(0, PROB)
os.environ["CUDA_HOME"] = "/usr/local/cuda-13.4"
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0"
spec = importlib.util.spec_from_file_location("cand_r19fc_board_src", PROB + "/cand_r19_fc.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
src = m.build_source(m.VARIANTS, m.MVARIANTS, m.FEATURES)
needle = "__global__ void __launch_bounds__((NW + (DSSE / 2097152) % 2) * 32, MINB) moe_gemm(GemmArgs a) {\n"
assert src.count(needle) == 1
src = src.replace(needle, needle + "  if constexpr (!GATED) { a.pdl = 1; a.dflow = 17; }\n")
pathlib.Path(OUT).mkdir(parents=True, exist_ok=True)
from torch.utils.cpp_extension import load_inline
name = "moe_board_r19fc_df17"
ext = load_inline(name=name, build_directory=OUT, cpp_sources="",
                  cuda_sources=src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + m.PYBIND + "\n}\n",
                  extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90,code=sm_90",
                                     "--expt-relaxed-constexpr", "-lineinfo"],
                  extra_cflags=["-O3"], verbose=False)
so = OUT + "/" + name + ".so"
cuo = "/usr/local/cuda-13.4/bin/cuobjdump"
sass = subprocess.run([cuo, "-sass", so], check=True, capture_output=True, text=True).stdout
pathlib.Path(ROOT + "/dev/research/r19fc_audit/board_df17.sass").write_text(sass)
print("built", so, "source_sha256", hashlib.sha256(src.encode()).hexdigest(), "sass_bytes", len(sass), flush=True)
