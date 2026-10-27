"""JIT build of the CUDA kernels (torch.utils.cpp_extension.load_inline): one extension from csrc/*.cu.

Architecture handling (the same as the validated board build):
  sm_90a (H100 / H200)  -gencode=arch=compute_90a,code=sm_90a   wgmma / setmaxnreg / clusters / PDL, the shipped configuration
  anything else         -gencode for the device + -DWV_EMU -DWV_STAGES=3: the wgmma / setmaxnreg kernels (wv9, wv) run as
                        an mma.sync emulation with the same roles, barriers, smem layouts (local testing on an RTX card);
                        slow and NOT a shipping configuration. C1 and SL are plain mma.sync kernels and run natively
                        (SL needs thread-block clusters: sm_90+).
A failed build leaves `extension()` returning None; the router then sends every step to the fall-back.
"""
from __future__ import annotations

import hashlib
import os
import time

import torch

CSRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "csrc")
SOURCES = ("c1_decode.cu", "sl_sliding.cu", "wv_verify_b1.cu", "wv9.cu")  # wv9.cu includes wv9_merge.cuh

_STATE = {"mod": None, "err": None, "info": "not built"}


def flags():
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    f = ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"]
    if major != 9:
        f += ["-DWV_EMU", "-DWV_STAGES=3"]
    f += os.environ.get("MUSE_ATTN_NVCC_FLAGS", "").split()  # e.g. -DWV9_SYNC_LOAD (racecheck builds), -lineinfo
    return arch, f


def extension():
    """The built module (c1_decode_forward, sl_forward, sl_clusters, wv_forward, wv9_forward), or None."""
    if _STATE["mod"] is None and _STATE["err"] is None:
        try:
            from torch.utils.cpp_extension import load_inline

            arch, fl = flags()
            texts = [open(os.path.join(CSRC, s)).read() for s in SOURCES]
            hdr = open(os.path.join(CSRC, "wv9_merge.cuh")).read()  # part of the build's identity
            tag = hashlib.sha1(("\n".join(texts) + hdr + arch + " ".join(fl)).encode()).hexdigest()[:12]
            t0 = time.time()
            _STATE["mod"] = load_inline(
                name=f"muse_attn_{tag}", cpp_sources=DECLARATIONS, cuda_sources=texts,
                functions=["c1_decode_forward", "sl_forward", "sl_clusters", "wv_forward", "wv9_forward"],
                extra_cuda_cflags=fl, extra_include_paths=[os.path.abspath(CSRC)], verbose=False)
            _STATE["info"] = f"sm_{arch}{'' if torch.cuda.get_device_capability()[0] == 9 else ' (emulation)'}, built in {time.time() - t0:.0f}s"
        except Exception as e:  # noqa: BLE001
            _STATE["err"] = f"{type(e).__name__}: {str(e)[-400:]}"
            _STATE["info"] = f"BUILD FAILED ({_STATE['err']})"
    return _STATE["mod"]


def info():
    return _STATE["info"]


# C++ declarations for the pybind wrappers load_inline generates (must match the launchers in csrc/)
DECLARATIONS = (
    "at::Tensor c1_decode_forward(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, "
    "at::Tensor ksc, at::Tensor vsc, at::Tensor invf, at::Tensor cnt, int64_t page, int64_t window, bool rope, int64_t chunk, "
    "int64_t gs, double sm_log2, double eps);\n"
    "int64_t sl_clusters(int64_t L, int64_t ns, int64_t smem, int64_t nw);\n"
    "at::Tensor sl_forward(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, "
    "at::Tensor ksc, at::Tensor vsc, at::Tensor invf, int64_t B, int64_t L, int64_t page, int64_t window, double sm_log2, "
    "double eps, int64_t ns, int64_t smem, int64_t qs_off, int64_t nw, int64_t ncl, int64_t push);\n"
    "at::Tensor wv_forward(at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, at::Tensor qkv, "
    "at::Tensor ksc, at::Tensor vsc, c10::optional<at::Tensor> invf, int64_t B, int64_t L, int64_t page, int64_t nsplit, "
    "int64_t window, double sm_log2, double eps);\n"
    "at::Tensor wv9_forward(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor qkv, "
    "at::Tensor ksc, at::Tensor vsc, int64_t B, int64_t L, int64_t page, int64_t nsplit, int64_t window, double sm_log2, "
    "double eps, int64_t cfg);\n")
