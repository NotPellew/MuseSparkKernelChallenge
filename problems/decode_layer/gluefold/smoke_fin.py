#!/usr/bin/env python3
"""sm_120 smoke of the K8 finisher device function (the full chain does not run here).

Compares gf_k8_epilogue to a torch transcription of _boundary2 and to reference._rms /
residual_coefficients. Replays once without host-zeroing the arrival counter.
"""
from __future__ import annotations

import os
import pathlib
import sys

import torch
from torch.utils.cpp_extension import load_inline

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import reference  # noqa: E402

EPI = (HERE / "gf_epilogue.inc").read_text()
CPP = """
void gf_smoke_run(torch::Tensor f, torch::Tensor s1, torch::Tensor s2, torch::Tensor hid,
                  torch::Tensor gpost, torch::Tensor gnext, torch::Tensor gate,
                  torch::Tensor slots, torch::Tensor ctr, int64_t R, int64_t NC, int64_t N);
"""
CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
""" + EPI + r"""
template <int R, int NC>
__global__ void gf_smoke_kern(const __nv_bfloat16* f, int M, int N) {
  gf_k8_epilogue<R, NC>(f, M, N, 4096, (int)blockIdx.x, (int)threadIdx.x);
}

void gf_smoke_run(at::Tensor f, at::Tensor s1, at::Tensor s2, at::Tensor hid,
                  at::Tensor gpost, at::Tensor gnext, at::Tensor gate,
                  at::Tensor slots, at::Tensor ctr, int64_t R, int64_t NC, int64_t N) {
  sk2_set_gf(s1, s2, hid, gpost, gnext, gate, slots, ctr);
  const int M = (int)f.size(0);
  const auto* fp = reinterpret_cast<const __nv_bfloat16*>(f.data_ptr());
  auto stream = at::cuda::getCurrentCUDAStream();
  if (R == 8 && NC == 256)
    gf_smoke_kern<8, 256><<<(int)N / (int)R, (int)NC, 0, stream>>>(fp, M, (int)N);
  else if (R == 32 && NC == 128)
    gf_smoke_kern<32, 128><<<(int)N / (int)R, (int)NC, 0, stream>>>(fp, M, (int)N);
  else if (R == 64 && NC == 128)
    gf_smoke_kern<64, 128><<<(int)N / (int)R, (int)NC, 0, stream>>>(fp, M, (int)N);
  else
    TORCH_CHECK(false, "gff smoke: bad geom");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


def rel(got, want) -> float:
    d = (got.float() - want.float()).norm()
    return float(d / want.float().norm().clamp_min(1e-30))


def torch_ab(gate: torch.Tensor):
    w = gate.float() / 0.3
    beta = 1.0 / (1.0 + torch.exp(-w))
    signeg = 1.0 / (1.0 + torch.exp(w))
    alpha = torch.sqrt(torch.clamp(signeg * (1.0 + beta), min=1e-3))
    return alpha, beta


def ref_from_stored(stored_bf16, s1, gpost, gnext, gate):
    """boundary2 on a bf16 GEMM tile: tail past N stays 0, both norms divide by 8192."""
    t, n = stored_bf16.shape
    f = torch.zeros(t, 8192, device=stored_bf16.device, dtype=torch.float32)
    f[:, :n] = stored_bf16.float() * (1.0 + gpost[:n].float())
    alpha, beta = reference.residual_coefficients(gate)
    s2 = alpha * s1 + beta * reference._rms(f, reference.POST_NORM_EPS)
    hid = reference._rms(s2) * (1.0 + gnext.float())
    return s2, hid


def formula_from_stored(stored_bf16, s1, gpost, gnext, gate):
    t, n = stored_bf16.shape
    f = torch.zeros(t, 8192, device=stored_bf16.device, dtype=torch.float32)
    f[:, :n] = stored_bf16.float() * (1.0 + gpost[:n].float())
    alpha, beta = torch_ab(gate)
    gamma = torch.rsqrt(f.pow(2).sum(-1, keepdim=True) / 8192.0 + 1e-8)
    nrm = f * gamma
    s2 = alpha * s1 + beta * nrm
    scale = torch.rsqrt(s2.pow(2).sum(-1, keepdim=True) / 8192.0 + 1e-5)
    hid = s2 * scale * (1.0 + gnext.float())
    return s2, hid


def main() -> None:
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    ext_dir = os.environ.get("GFF_SMOKE_EXT", "/tmp/gff_smoke_ext")
    os.makedirs(ext_dir, exist_ok=True)
    ext = load_inline(
        name="gff_smoke_fin",
        cpp_sources=CPP,
        cuda_sources=CUDA,
        functions=["gf_smoke_run"],
        extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}", "--ptxas-options=-v"],
        extra_include_paths=[],
        with_pytorch_error_handling=False,
        verbose=True,
        build_directory=ext_dir,
    )
    dev = "cuda"
    g = torch.Generator(device=dev)
    g.manual_seed(20261029)
    # Weight-sized vectors, not a full generate_weights (the epilogue only sees these).
    gpost = (torch.randn(8192, generator=g, device=dev) * 0.05).to(torch.bfloat16)
    gnext = (torch.randn(8192, generator=g, device=dev) * 0.05).to(torch.bfloat16)
    gate = (torch.randn(8192, generator=g, device=dev) * 0.3).to(torch.bfloat16)
    cases = (
        (1, 1024, 8, 256),
        (8, 1024, 8, 256),
        (16, 8192, 32, 128),
        (32, 8192, 64, 128),
    )
    worst_formula = 0.0
    worst_ref = 0.0
    for tokens, n, rows, nc in cases:
        stored = (torch.randn(tokens, n, generator=g, device=dev) * 0.5).to(torch.bfloat16)
        s1 = torch.randn(tokens, 8192, generator=g, device=dev)
        s1_buf = torch.empty(32, 8192, device=dev)
        s2_buf = torch.empty(32, 8192, device=dev)
        hid_buf = torch.empty(32, 8192, device=dev, dtype=torch.bfloat16)
        slots = torch.empty(256, 32, device=dev)
        ctr = torch.zeros((), device=dev, dtype=torch.int32)
        s1_buf.zero_()
        s1_buf[:tokens].copy_(s1)
        want_s2, want_hid = ref_from_stored(stored, s1, gpost, gnext, gate)
        form_s2, form_hid = formula_from_stored(stored, s1, gpost, gnext, gate)
        for launch in (1, 2):
            slots.fill_(float("nan"))
            if launch == 2:
                s2_buf.zero_()
                hid_buf.zero_()
            ext.gf_smoke_run(stored, s1_buf, s2_buf, hid_buf, gpost, gnext, gate, slots, ctr, rows, nc, n)
            torch.cuda.synchronize()
            got_ctr = int(ctr.item())
            if got_ctr != 0:
                raise SystemExit(f"FAIL T={tokens} launch={launch} counter {got_ctr} (reset missing)")
            got_s2 = s2_buf[:tokens]
            got_hid = hid_buf[:tokens]
            rf = rel(got_s2, form_s2)
            rr = rel(got_s2, want_s2)
            hf = rel(got_hid, form_hid)
            hr = rel(got_hid, want_hid.to(torch.bfloat16))
            worst_formula = max(worst_formula, rf, hf)
            worst_ref = max(worst_ref, rr, hr)
            print(
                f"T={tokens:2d} N={n:4d} launch={launch}  s2 formula {rf:.3e} ref {rr:.3e}  "
                f"hid formula {hf:.3e} ref {hr:.3e}",
                flush=True,
            )
            if rf > 1e-4 or hf > 2e-3:
                raise SystemExit(f"FAIL T={tokens} launch={launch} tight formula s2 {rf:.3e} hid {hf:.3e}")
            if rr > 0.03 or hr > 0.03:
                raise SystemExit(f"FAIL T={tokens} launch={launch} reference s2 {rr:.3e} hid {hr:.3e}")
            if n < 8192:
                alpha, _beta = torch_ab(gate)
                tail = rel(got_s2[:, n:], alpha[n:] * s1[:, n:])
                if tail > 1e-4:
                    raise SystemExit(f"FAIL T={tokens} tail is not alpha*s1 (rel {tail:.3e})")
        # Counter was not host-zeroed between launches. Launch 2 matching means the device reset it.
    print(f"SMOKE PASS  worst formula {worst_formula:.3e}  worst ref {worst_ref:.3e}", flush=True)


if __name__ == "__main__":
    main()
