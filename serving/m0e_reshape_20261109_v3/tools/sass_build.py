"""(v2: also handles the one-build kernel_defines.) Compile every shipped WGS build of one source tree for sm_90a with the judge's nvcc 13.0.88 and dump its SASS.

usage: .venv-judge/bin/python -B sass_build.py <tree root> <out dir> [label ...]

For each build the tree's own build.py gives the source (cuda_source), the define tuple (kernel_defines for the three
scale formats: lut, prmt, sc6; main and small), the extension name and the extra nvcc flags (_cuda_cflags), exactly
as the build child passes them to torch's load_inline. load_inline's CUDA file is reproduced byte for byte (its three
#include lines, then the source), and torch 2.14.1's own nvcc flag list is used
(torch.utils.cpp_extension._write_ninja_file_to_build_library: TORCH_EXTENSION_NAME, TORCH_API_INCLUDE_EXTENSION_H,
the -isystem include dirs, COMMON_NVCC_FLAGS, no extra arch flags because ours carry -gencode, -fPIC, the extra
flags, -std=c++20). The only change: -cubin (device code only) instead of -c, because the local GCC 15 cannot build
torch's host code under CUDA 13.0. Header shim as in problems/decode_layer/rebase/lab/nvcc13_check.py: headers
torch includes that the 13.0 wheels lack (cusparse/cublas, from 13.4; host-only) and glibc 2.41's mathcalls.h
without its rsqrt declaration (clashes with 13.0's math_functions.h).

Guards: MemAvailable >= 10 GiB before every nvcc launch, one nvcc at a time (the nvcc13 wrapper also takes a global
compile slot). Every launch is appended to <out dir>/receipts.jsonl (command, rc, seconds, MemAvailable).
Outputs per build: <label>.cu, <label>.cubin, <label>.sass (cuobjdump -sass), <label>.res (cuobjdump -res-usage),
<label>.ptxas.txt (nvcc's own output). No flag beyond the production ones is added (no -Xptxas -v).
"""

import importlib.util
import json
import os
import pathlib
import shlex
import subprocess
import sys
import sysconfig
import time

NVCC = os.path.expanduser("~/.local/cuda13.0/nvcc13")
CUOBJDUMP = "/usr/local/cuda-13.4/bin/cuobjdump"
MIN_AVAIL_KIB = 10 * 1024 * 1024


def load_build(tree):
    path = pathlib.Path(tree) / "python/sglang/srt/layers/moe/muse_spark_wgs/build.py"
    spec = importlib.util.spec_from_file_location("wgs_build_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def specs(b):
    """(label, extension name, define tuple, extra nvcc flags) for the six builds, via the tree's own functions."""
    src = b.cuda_source()
    out = []
    for fmt, prmt, sc6 in (("lut", False, False), ("prmt", True, False), ("sc6", True, True)):
        d = b.kernel_defines(prmt=prmt, sc6=sc6)
        # (main, small) pairs before the one-build change; one define tuple (of strings, maybe empty) after it
        pairs = [("main", tuple(d))] if not d or isinstance(d[0], str) else list(zip(("main", "small"), d))
        for which, defines in pairs:
            defines = tuple(defines)
            if hasattr(b, "_with_dq7"):  # the pre-reshape build adds -DOKC_DQ7=1 inside _ext
                defines = b._with_dq7(defines)
            name = b.extension_name(defines, src, "90a")
            out.append((f"{fmt}_{which}", name, defines, b._cuda_cflags(defines, "90a")))
    return src, out


def shim_dir(work):
    shim = work / "shim"
    if shim.exists():
        return shim
    (shim / "bits").mkdir(parents=True)
    have = {p.name for p in pathlib.Path(os.path.expanduser("~/.local/cuda13.0")).rglob("*")
            if p.suffix in (".h", ".hpp", ".cuh")}
    for h in pathlib.Path("/usr/local/cuda-13.4/include").iterdir():
        if h.is_file() and h.suffix in (".h", ".hpp") and h.name not in have:
            (shim / h.name).symlink_to(h)
    mc = pathlib.Path("/usr/include/x86_64-linux-gnu/bits/mathcalls.h")
    (shim / "bits" / "mathcalls.h").write_text(
        "".join(ln for ln in mc.read_text().splitlines(True) if "__MATHCALL_VEC (rsqrt,," not in ln))
    return shim


def mem_avail_kib():
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1])
    return 0


def main():
    tree, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    only = set(sys.argv[3:])
    out.mkdir(parents=True, exist_ok=True)
    import torch.utils.cpp_extension as ce

    b = load_build(tree)
    src, builds = specs(b)
    shim = shim_dir(out)
    system_includes = ce.include_paths("cuda")
    system_includes = [p for p in system_includes if "cuda-13.4" not in p and not p.startswith("/usr/local/cuda")]
    system_includes.append(sysconfig.get_path("include", scheme="posix_prefix"))
    manifest = []
    for label, name, defines, cflags in builds:
        if only and label not in only:
            continue
        cu = out / f"{label}.cu"
        # load_inline: cuda_sources.insert(0..2, includes), then "\n".join
        cu.write_text("\n".join(["#include <torch/types.h>", "#include <cuda.h>", "#include <cuda_runtime.h>", src]))
        cub = out / f"{label}.cubin"
        flags = [f"-DTORCH_EXTENSION_NAME={name}", "-DTORCH_API_INCLUDE_EXTENSION_H"]
        flags += [f"-I{shim}"]
        for inc in system_includes:
            flags += ["-isystem", inc]
        flags += list(ce.COMMON_NVCC_FLAGS)
        flags += ["--compiler-options", "-fPIC"]
        flags += list(cflags)
        flags += ["-std=c++20"]
        cmd = [NVCC, "-cubin", *flags, str(cu), "-o", str(cub)]
        avail = mem_avail_kib()
        if avail < MIN_AVAIL_KIB:
            raise SystemExit(f"MemAvailable {avail} KiB < 10 GiB: not launching nvcc for {label}")
        env = dict(os.environ, MAX_JOBS="1")
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        dt = time.time() - t0
        (out / f"{label}.ptxas.txt").write_text(r.stdout + r.stderr)
        rec = {"label": label, "name": name, "defines": list(defines), "rc": r.returncode, "seconds": round(dt, 1),
               "mem_avail_kib_before": avail, "cmd": " ".join(shlex.quote(c) for c in cmd),
               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0))}
        with open(out / "receipts.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"{label}: rc {r.returncode} in {dt:.1f}s ({name})", flush=True)
        if r.returncode:
            print((r.stdout + r.stderr)[-3000:], flush=True)
            raise SystemExit(1)
        sass = subprocess.run([CUOBJDUMP, "-sass", str(cub)], capture_output=True, text=True, check=True).stdout
        (out / f"{label}.sass").write_text(sass)
        res = subprocess.run([CUOBJDUMP, "-res-usage", str(cub)], capture_output=True, text=True, check=True).stdout
        (out / f"{label}.res").write_text(res)
        manifest.append({"label": label, "name": name, "defines": list(defines), "cflags": list(cflags)})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
