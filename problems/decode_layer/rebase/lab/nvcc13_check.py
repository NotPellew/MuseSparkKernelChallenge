"""Compile-only check of a rebase candidate's CUDA extensions with the JUDGE's nvcc 13.0.88 (~/.local/cuda13.0/nvcc13,
dev/kb/infra.md §Local judge compiler), device code only (-cubin, sm_90a): catches what the judge's stricter compiler
rejects (e.g. brace-init narrowing, PTX it does not know) without a box job.

The candidate's own build functions run (as in compile_sm90.py, device capability patched to (9, 0)); load_inline is
replaced by: write the .cu, compile `nvcc13 -cubin -arch=sm_90a <the build's flags>` with torch's include paths, keep
the cubin (optional SASS dump dir), return a stub module. Nothing is launched.
usage: python3 nvcc13_check.py <candidate.py> [att] [moe] [bfp] [--out DIR]"""
import importlib.util
import os
import pathlib
import subprocess
import sys
import tempfile

args = [a for a in sys.argv[1:]]
outdir = None
if "--out" in args:
    i = args.index("--out")
    outdir = pathlib.Path(args[i + 1])
    del args[i:i + 2]
cand = pathlib.Path(args[0]).resolve()
which = set(args[1:]) or {"att", "moe", "bfp"}
NVCC = os.path.expanduser("~/.local/cuda13.0/nvcc13")

import torch  # noqa: E402
import torch.utils.cpp_extension as ce  # noqa: E402

torch.cuda.get_device_capability = lambda *a, **k: (9, 0)
incs = [f"-I{p}" for p in ce.include_paths()] + [f"-I{os.path.join(sys.prefix, 'include', 'python3.12')}"]
import sysconfig  # noqa: E402
incs.append(f"-I{sysconfig.get_paths()['include']}")
work = pathlib.Path(tempfile.mkdtemp(prefix="nvcc13_"))
fails = 0
# Header shim (searched before the system dirs, adds nothing that 13.0 has):
# - the host-library headers torch includes but the 13.0 wheels lack (cusparse.h, cublas*.h, ...) from 13.4;
# - glibc >= 2.41's bits/mathcalls.h without its C23 rsqrt declaration, which clashes with CUDA 13.0's
#   crt/math_functions.h (exception specification); device code is unaffected.
SHIM = work / "shim"
(SHIM / "bits").mkdir(parents=True)
have = {p.name for p in pathlib.Path(os.path.expanduser("~/.local/cuda13.0")).rglob("*") if p.suffix in (".h", ".hpp", ".cuh")}
for h in pathlib.Path("/usr/local/cuda-13.4/include").iterdir():
    if h.is_file() and h.suffix in (".h", ".hpp") and h.name not in have:
        (SHIM / h.name).symlink_to(h)
mc = pathlib.Path("/usr/include/x86_64-linux-gnu/bits/mathcalls.h")
(SHIM / "bits" / "mathcalls.h").write_text("".join(ln for ln in mc.read_text().splitlines(True)
                                                    if "__MATHCALL_VEC (rsqrt,," not in ln))


class Stub:
    def __getattr__(self, name):
        return lambda *a, **k: 0


def _li(name, cpp_sources=None, cuda_sources=None, functions=None, extra_cuda_cflags=None, **k):
    global fails
    src = cuda_sources if isinstance(cuda_sources, str) else "\n".join(cuda_sources or [])
    flags = [f for f in (extra_cuda_cflags or []) if not f.startswith("-gencode") and f != "-lineinfo"]
    cu = work / f"{name}.cu"
    cu.write_text(src)
    cub = (outdir or work) / f"{name}.cubin"
    cub.parent.mkdir(parents=True, exist_ok=True)
    cmd = [NVCC, "-cubin", "-arch=sm_90a", "-std=c++20", "--expt-relaxed-constexpr", "-DTORCH_EXTENSION_NAME=" + name,
           "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__", "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
           "-D__CUDA_NO_HALF2_OPERATORS__", *flags, *incs, f"-I{SHIM}", str(cu), "-o", str(cub)]
    if os.environ.get("NVCC13_PTXAS"):   # ptxas -v resource lines into <out>/<name>.ptxas.txt
        cmd.insert(1, "-Xptxas"); cmd.insert(2, "-v")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if os.environ.get("NVCC13_PTXAS"):
        (cub.parent / f"{name}.ptxas.txt").write_text(r.stdout + r.stderr)
    errs = [ln for ln in (r.stdout + r.stderr).splitlines() if "error" in ln.lower()]
    if r.returncode:
        fails += 1
        print(f"FAIL {name} rc={r.returncode}", flush=True)
        for ln in (errs or (r.stdout + r.stderr).splitlines()[-15:])[:20]:
            print("   ", ln[:300], flush=True)
    else:
        print(f"ok   {name} ({cub.stat().st_size} B cubin)", flush=True)
    return Stub()


ce.load_inline = _li
spec = importlib.util.spec_from_file_location("cand_mod", cand)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if hasattr(mod, "load_inline"):
    mod.load_inline = _li
if "att" in which:
    mod._att7()
if "moe" in which:
    mod._MA_SFX = mod._MA_SFX_IF_PRMT
    for d in (mod.MOE_TINY_DEFINES, mod.MOE_TINY2_DEFINES, mod.MOE_MID_DEFINES, mod._main_defines(mod._MA_SFX)):
        mod._moe_build(d)
if "bfp" in which:
    mod.bfp__get_ext()
if "glue" in which and hasattr(mod, "_np_glue_ext"):
    mod._np_glue_ext()
if "glue" in which and hasattr(mod, "_np_glue2_ext"):
    mod._np_glue2_ext()
print("NVCC13 CHECK", cand.name, "ALL OK" if fails == 0 else f"{fails} FAILED", flush=True)
