"""Compile fsk kernels only (no torch) with ptxas -v: regs / spills per variant. usage: ptxas_fsk.py <post.py> <arch> <S,D,SEGG,MAXSEG>..."""
import os, re, subprocess, sys
src = open(sys.argv[1]).read()
cuda = src.split('_FSK_CUDA = r"""', 1)[1].split('"""', 1)[0]
cuda = cuda.split("#include <torch/extension.h>", 1)[0]
arch = sys.argv[2]
inst = ""
for k in sys.argv[3:]:
    S, D, SEGG, MAXSEG, PR = (int(v) for v in (k + ",0").split(",")[:5])
    inst += f"template __global__ void fsk::fsk_main<{S},{D},{SEGG},{MAXSEG},{PR}>(fsk::MainArgs);\n"
    l = f"template __global__ void fsk::fsk_sum<{SEGG},{MAXSEG}>(fsk::SumArgs);\n"
    inst += "" if l in inst else l
os.makedirs("r21/build", exist_ok=True)
fn = f"r21/build/fsk_only_{arch}.cu"
open(fn, "w").write(cuda + "\n" + inst)
cmd = ["nvcc", "-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}", "--expt-relaxed-constexpr",
       "-cubin", "-Xptxas", "-v", "-o", fn.replace(".cu", ".cubin"), fn]
r = subprocess.run(cmd, capture_output=True, text=True)
out = r.stdout + r.stderr
for line in out.splitlines():
    if "error" in line.lower() or "Used" in line or "spill" in line or "Compiling entry" in line or "warning" in line.lower():
        print(line)
sys.exit(r.returncode)
