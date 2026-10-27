"""JIT build of the CUDA kernels (torch.utils.cpp_extension.load_inline): one extension from csrc/moe_w4a16_ext.cu.

Build flags are the board file's (problems/moe_w4a16/cand_r18_fb.py `_build_ext`):
  -O3 -std=c++20 --expt-relaxed-constexpr -lineinfo -gencode=arch=compute_<MN>,code=sm_<MN>
for the device's compute capability MN (H100 / H200: 90, i.e. sm_90 - NOT sm_90a; the kernels use mma.sync, cp.async, red.release /
fence.acq_rel and griddepcontrol only, all available from sm_90). tools/ compares the SASS of this build with the board's.

Environment:
  MUSE_MOE_ARCH      "9.0": cross-build for that capability without touching the GPU (CPU-only checks)
  MUSE_MOE_NVCC_FLAGS  extra nvcc flags, e.g. the test hooks -DMOE_TEST_SLOW_PRODUCER -DMOE_TEST_NOPOLL -DMOE_TEST_NO_FLUSH_BARRIER
                     (they are part of the build's identity: a different flag set builds a different extension)
A failed build leaves `extension()` returning None; MuseMoE then sends every call to the fall-back.
"""
from __future__ import annotations

import hashlib
import os
import time

import torch

CSRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "csrc")
SOURCE = "moe_w4a16_ext.cu"       # includes moe_w4a16.cuh
HEADER = "moe_w4a16.cuh"

_STATE = {"mod": None, "err": None, "info": "not built"}


def capability():
    cap = os.environ.get("MUSE_MOE_ARCH")
    if cap:
        major, minor = (int(c) for c in cap.split("."))
    else:
        major, minor = torch.cuda.get_device_capability()
    return major, minor


def flags():
    major, minor = capability()
    arch = f"{major}{minor}"
    f = ["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}", "--expt-relaxed-constexpr", "-lineinfo"]
    f += os.environ.get("MUSE_MOE_NVCC_FLAGS", "").split()
    return arch, f


def extension():
    """The built module (variant_names, variant_info, variant_smem, set_max_smem, max_blocks_per_sm, k1, k2, k3), or None."""
    if _STATE["mod"] is None and _STATE["err"] is None:
        saved_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        try:
            from torch.utils.cpp_extension import load_inline

            arch, fl = flags()
            text = open(os.path.join(CSRC, SOURCE)).read()
            hdr = open(os.path.join(CSRC, HEADER)).read()  # part of the build's identity
            tag = hashlib.sha1((text + hdr + arch + " ".join(fl)).encode()).hexdigest()[:12]
            major, minor = capability()
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
            t0 = time.time()
            _STATE["mod"] = load_inline(
                name=f"muse_moe_{tag}", cpp_sources="", cuda_sources=text, extra_cuda_cflags=fl, extra_cflags=["-O3"],
                extra_include_paths=[os.path.abspath(CSRC)], verbose=False)
            _STATE["info"] = f"sm_{arch}, built in {time.time() - t0:.0f}s"
        except Exception as e:  # noqa: BLE001
            _STATE["err"] = f"{type(e).__name__}: {str(e)[-600:]}"
            _STATE["info"] = f"BUILD FAILED ({_STATE['err']})"
        finally:
            if saved_arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = saved_arch
    return _STATE["mod"]


def info():
    return _STATE["info"]
