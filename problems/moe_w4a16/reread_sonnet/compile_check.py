#!/usr/bin/env python3
"""Compile the WGS main build of a candidate (judge nvcc 13.0, sm_90a, extra -D flags) and print ptxas regs/spills.
usage: .venv/bin/python compile_check.py cand.py [-DOKC_DEBUG=1 -DOKC_STX=1 ...]"""
import ast, re, subprocess, sys, sysconfig, tempfile, pathlib
sys.path.insert(0, "dev/tools")
import preflight as pf
path = pathlib.Path(sys.argv[1]); extra = sys.argv[2:]
src = None
for n in ast.parse(path.read_text()).body:
    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "CUDA_SRC":
        src = ast.literal_eval(n.value)
import torch.utils.cpp_extension as ce
incs = [f"-I{p}" for p in ce.include_paths()] + [f"-I{sysconfig.get_paths()['include']}"]
with tempfile.TemporaryDirectory() as tmp:
    work = pathlib.Path(tmp); shim = pf.make_shim(work)
    f = work / "p.cu"; f.write_text("#include <torch/types.h>\n#include <cuda.h>\n#include <cuda_runtime.h>\n" + src)
    cmd = [pf.find_nvcc(), "-cubin", "-arch=sm_90a", "-std=c++20", "--expt-relaxed-constexpr", "-DTORCH_EXTENSION_NAME=probe", "-DTORCH_API_INCLUDE_EXTENSION_H",
           "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__", "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__",
           "-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_DQ7=1", "-DOKC_PRMTSC=1", *extra, *incs, f"-I{shim}", "-Xptxas=-v", str(f), "-o", str(work / "p.cubin")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    out = r.stdout + r.stderr
    print("rc", r.returncode)
    for ln in out.splitlines():
        if "error" in ln.lower() or re.search(r"Used \d+ registers|spill", ln): print(ln[:200])
