#!/usr/bin/env python3
"""Does nvcc keep hand-written setmaxnreg when the kernel has launch bounds?

dev/tools/setmaxnreg_check.sh is the authoritative local check: CUDA 13.4 keeps
SETMAXREG iff the kernel declares __launch_bounds__(threads, minBlocks), and
drops it with info C7508 (rc=0) otherwise. --use_fast_math does not matter.
This file is the with-bounds half (256, 1), matching v18 wide2's ss_gemm.
It does not run a kernel and does not need a GPU.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

CU = r"""
#include <cuda_runtime.h>
__global__ void __launch_bounds__(256, 1) k_maxnreg(int* out) {
  int tid = threadIdx.x;
  if (tid >= 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 64;");
    if (tid == 128) out[0] = 1;
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 192;");
    float a = 0.f;
    for (int j = 0; j < 32; ++j) a += float(j + tid);
    if (tid == 0) out[1] = (int)a;
  }
}
"""


def main():
    nvcc = os.environ.get("NVCC", "/usr/local/cuda-13.4/bin/nvcc")
    cuobj = os.environ.get("CUOBJDUMP", "/usr/local/cuda/bin/cuobjdump")
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "maxnreg_probe.cu"
        cubin = Path(td) / "maxnreg_probe.cubin"
        ptx = Path(td) / "maxnreg_probe.ptx"
        src.write_text(CU)
        cmd = [nvcc, "-cubin", "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", str(src), "-o", str(cubin)]
        rc = subprocess.run(cmd).returncode
        print("nvcc_rc", rc)
        if rc != 0:
            return rc
        sass = subprocess.check_output([cuobj, "-sass", str(cubin)], text=True, errors="replace")
        hits = [ln.strip() for ln in sass.splitlines() if "SETMAXREG" in ln or "maxnreg" in ln.lower()]
        print("sass_hits", len(hits))
        for ln in hits:
            print(ln)
        subprocess.check_call([nvcc, "-ptx", "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", str(src), "-o", str(ptx)])
        ptx_hits = [ln.strip() for ln in ptx.read_text().splitlines() if "setmaxnreg" in ln]
        print("ptx_hits", len(ptx_hits))
        for ln in ptx_hits:
            print(ln)
        kept = any("USETMAXREG" in ln for ln in hits) and len(ptx_hits) >= 2
        print("kept" if kept else "ELIDED")
        return 0 if kept else 1


if __name__ == "__main__":
    sys.exit(main())
