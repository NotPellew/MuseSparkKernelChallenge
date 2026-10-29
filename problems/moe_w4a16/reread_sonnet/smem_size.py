#!/usr/bin/env python3
"""sizeof(okc::Smem) + dynamic smem of the WGS main build for a candidate (judge nvcc 13.0, sm_90a).
usage: .venv/bin/python smem_size.py cand.py   (prints the sizes; limit 232448 B = 227 KB)"""
import ast, os, re, subprocess, sys, sysconfig, tempfile, pathlib
sys.path.insert(0, "dev/tools")
import preflight as pf
path = pathlib.Path(sys.argv[1])
tree = ast.parse(path.read_text())
src = None
for n in tree.body:
    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "CUDA_SRC":
        src = ast.literal_eval(n.value)
assert src
import torch.utils.cpp_extension as ce
incs = [f"-I{p}" for p in ce.include_paths()] + [f"-I{sysconfig.get_paths()['include']}"]
nvcc = pf.find_nvcc()
with tempfile.TemporaryDirectory() as tmp:
    work = pathlib.Path(tmp); shim = pf.make_shim(work)
    probe = src + "\nnamespace okc { typedef char sz_t[sizeof(Smem)]; sz_t* probe_ptr = 1; typedef char dz_t[((sizeof(Smem) + 127) / 128) * 128 + (size_t)WGS_NS * UNIT_BYTES + (size_t)WGS_NX * WGS_XS]; dz_t* probe_dyn = 1; }\n"
    f = work / "p.cu"; f.write_text("#include <torch/types.h>\n#include <cuda.h>\n#include <cuda_runtime.h>\n" + probe)
    cmd = [nvcc, "-cubin", "-arch=sm_90a", "-std=c++20", "--expt-relaxed-constexpr", "-DTORCH_EXTENSION_NAME=probe", "-DTORCH_API_INCLUDE_EXTENSION_H",
           "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__", "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__",
           "-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_DQ7=1", "-DOKC_PRMTSC=1", *incs, f"-I{shim}", str(f), "-o", str(work / "p.cubin")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print((r.stdout + r.stderr)[-1500:])
    for ln in (r.stdout + r.stderr).splitlines():
        m = re.search(r"char \(\*\)\[(\d+)\]", ln)
        if m: print("size", m.group(1))
