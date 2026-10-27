"""Python side of wstream (dev copy; the candidates embed the same code)."""
from __future__ import annotations

import os
import time

import torch

from ws_kernel import WS_CPP, WS_SRC

_MOD = None


def build(verbose=False):
    global _MOD
    if _MOD is not None:
        return _MOD
    from torch.utils.cpp_extension import load_inline

    cc = torch.cuda.get_device_capability()
    arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
    bdir = os.environ.get("WS_BUILD_DIR", f"/tmp/okc_tough_ext/ws_{arch}")
    os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    _MOD = load_inline(
        "okc_wstream", WS_CPP, cuda_sources=WS_SRC, functions=["ws_launch", "ws_max_clusters", "ws_smem", "ws_memset"],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "--use_fast_math"],
        build_directory=bdir, verbose=verbose)
    print(f"[ws] build {time.time() - t0:.1f}s arch=sm_{arch}")
    return _MOD


def pack(w: torch.Tensor) -> torch.Tensor:
    """[N, K] bf16 -> [N/16, K/16, 512 B] in mma.m16n8k16 A-fragment lane order (lossless permutation)."""
    n, k = w.shape
    v = w.contiguous().view(n // 16, 2, 8, k // 16, 2, 4, 2)  # rb, rh, g, kb, kh, t, p
    v = v.permute(0, 3, 2, 5, 4, 1, 6).contiguous()  # rb, kb, g, t, kh, rh, p
    return v.view(n // 16, k // 16, 256)


def pack_hilo(hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    return torch.stack([pack(hi), pack(lo)], dim=2).contiguous()  # rb, kb, 2, 256 bf16


def unpack(p: torch.Tensor, n: int, k: int) -> torch.Tensor:
    v = p.view(n // 16, k // 16, 8, 4, 2, 2, 2).permute(0, 5, 2, 1, 4, 3, 6).contiguous()
    return v.view(n, k)


# cfg = (MT, BN, S, KBS, NSTAGE, WK, flags(bit0 evict_first, bit1 x preload), minsmem)
def run(cfg, x, wp, n, hilo, out=None):
    mt, bn, s, kbs, nst, wk, ev, minsmem = cfg
    m, k = x.shape
    if out is None:
        out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
    err = _MOD.ws_launch(mt, int(hilo), wp.data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, bn // 16, wk, kbs, nst, s,
                         ev, minsmem, torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"ws_launch {cfg} -> cuda error {err}")
    return out


def smem(cfg, m, k, hilo):
    mt, bn, s, kbs, nst, wk, ev, minsmem = cfg
    return _MOD.ws_smem(mt, int(hilo), m, k, bn // 16, wk, kbs, nst, s, ev, minsmem)


def max_clusters(cfg, m, n, k, hilo):
    mt, bn, s, kbs, nst, wk, ev, minsmem = cfg
    return _MOD.ws_max_clusters(mt, int(hilo), m, n, k, bn // 16, wk, kbs, nst, s, ev, minsmem)
