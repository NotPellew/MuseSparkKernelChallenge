"""Cross-compile the ck(+ckw) module of a candidate for sm_90a (no GPU needed): ptxas register / spill / wgmma
serialization report. usage: xc90.py CAND.py [OUTDIR]"""
import importlib.util
import os
import subprocess
import sys
import sysconfig

import torch
from torch.utils import cpp_extension

spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/xc90"
os.makedirs(out, exist_ok=True)
lines = []
for vv in M.CK_VARIANTS:
    nw, rb, nt, s, gated = vv[:5]
    pr = vv[5] if len(vv) > 5 else 0
    minb = vv[6] if len(vv) > 6 else 1
    t2 = vv[7] if len(vv) > 7 else 0
    lines.append(f"  {{(CkFn)ck::ck_gemm<{nw},{rb},{nt},{s},{'true' if gated else 'false'},{pr},{minb},"
                 f"{'true' if t2 else 'false'}>, {nw}, {rb}, {nt}, {s}, {gated}, {pr}, {minb}, {t2}}},")
src = M._CK_CUDA.replace("@@VARIANTS@@", "\n".join(lines)) + M._ckw_source() + (M._ckw2_source() if M.CKW2_VARIANTS else "")
src += "\nPYBIND11_MODULE(xc90mod, m) {\n" + M._CK_PYBIND + M._CKW_PYBIND + (M._CKW2_PYBIND if M.CKW2_VARIANTS else "") + "\n}\n"
cu = os.path.join(out, "mod.cu")
open(cu, "w").write(src)
inc = cpp_extension.include_paths(device_type="cuda") if "device_type" in cpp_extension.include_paths.__code__.co_varnames \
    else cpp_extension.include_paths(cuda=True)
cmd = [os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda-13.4"), "bin", "nvcc"), "-c", cu, "-o",
       os.path.join(out, "mod.o"), "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a",
       "--expt-relaxed-constexpr", "-Xptxas", "-v", "-DTORCH_EXTENSION_NAME=xc90mod", "-D_GLIBCXX_USE_CXX11_ABI=1",
       "--compiler-options", "-fPIC", "-I" + sysconfig.get_paths()["include"]]
cmd += ["-I" + p for p in inc]
r = subprocess.run(cmd, capture_output=True, text=True)
log = r.stdout + r.stderr
open(os.path.join(out, "ptxas.log"), "w").write(log)
print("rc", r.returncode)
for ln in log.splitlines():
    if ("ckw" in ln and ("registers" in ln or "spill" in ln or "Compiling" in ln)) or "error" in ln.lower() \
            or "warning" in ln.lower():
        print(ln[:300])
