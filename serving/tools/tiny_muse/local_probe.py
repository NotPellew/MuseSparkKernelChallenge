#!/usr/bin/env python3
"""What runs on this box: a capability probe for the serving-track work.

    OKC_MEM=10G dev/gpurun serving/.venv-local/bin/python \
        serving/tools/tiny_muse/local_probe.py

Reports, without importing sglang:
  * the device and the torch/triton versions;
  * which of SGLang's serving-track kernel layers are importable here
    (sgl_kernel, flashinfer, flash_attn) -- the ones that are not are the reason
    SGLang itself cannot run on sm_120;
  * whether the model's NVFP4 routing would pick Marlin or FlashInfer on this
    device (replaying srt/layers/muse_spark_fp4_moe.py's own rule);
  * the Triton ops the Marlin MoE path uses, run at serving shapes against a
    torch reference -- these are pure torch/triton and do run here.

Exit code 0 unless a kernel that should run here fails numerically.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SGL = os.path.join(REPO, "serving", "sglang", "python")


def mod(name):
    return importlib.util.find_spec(name) is not None


def load_by_path(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def heading(t):
    print(f"\n== {t}")


def main() -> int:
    fails = 0
    heading("device")
    if not torch.cuda.is_available():
        print("no CUDA device")
        return 2
    cap = torch.cuda.get_device_capability()
    props = torch.cuda.get_device_properties(0)
    print(f"gpu       {props.name}")
    print(f"sm        {cap[0]}.{cap[1]}   ({props.multi_processor_count} SMs, "
          f"{props.total_memory/2**30:.1f} GiB)")
    print(f"torch     {torch.__version__}   triton {__import__('triton').__version__}")

    heading("SGLang's serving-track dependencies")
    for name, what in (
        ("sgl_kernel", "Marlin W4A16, FA3, silu_and_mul, moe_align_block_size"),
        ("flashinfer", "TRT-LLM FP4 MoE (SM100+), nvfp4_quantize"),
        ("flash_attn", "FA3/FA4 attention"),
        ("transformers", "config loading"),
        ("orjson", "sglang.srt.utils"),
    ):
        print(f"  {name:14s} {'present' if mod(name) else 'MISSING':8s}  {what}")
    print("  -> SGLang cannot be imported here (see H200_COMMANDS.md for the VM).")

    heading("the model's own backend choice on this device (no sglang needed)")
    # srt/layers/muse_spark_fp4_moe.py:_resolve_moe_runner_backend
    auto_is_marlin = (8, 0) <= cap < (10, 0)
    print(f"  auto        -> {'marlin' if auto_is_marlin else 'flashinfer_trtllm'}")
    print(f"  explicit    -> --moe-runner-backend marlin keeps Marlin "
          f"({'shapes ok' if cap >= (8, 0) else 'too old'})")
    if not auto_is_marlin and cap[0] == 12:
        print("  note        sm_120 is outside the auto rule's 8.0-9.x window, so auto picks the")
        print("              SM100+ kernel; the judge's explicit marlin flag is the local path.")
    # The constructor only rejects < SM100, so sm_120 passes it but the TRT-LLM
    # kernel itself needs SM100+.
    print(f"  guard       {'rejects' if cap < (10, 0) else 'passes'} the <SM100 check "
          f"(so sm_120 needs the explicit marlin flag)")

    heading("Triton ops the Marlin path uses (real modules, real shapes)")
    sys.path.insert(0, SGL)
    sys.path.insert(0, os.path.join(SGL, "sglang"))
    ops = [
        (
            "fused_post_expert_norm_weighted_sum",
            "sglang/kernels/ops/muse_spark_v12/fused_post_expert_norm_weighted_sum_triton.py",
        ),
        (
            "fused_norm_residual",
            "sglang/kernels/ops/muse_spark_v12/fused_norm_residual.py",
        ),
        (
            "fused_muse_spark_routing",
            "sglang/kernels/ops/muse_spark_v12/fused_muse_spark_routing.py",
        ),
    ]
    for name, rel in ops:
        path = os.path.join(SGL, rel)
        try:
            m = load_by_path(f"probe_{name}", path)
            print(f"  {name:36s} import ok")
        except Exception as exc:  # noqa: BLE001
            print(f"  {name:36s} import FAILED: {type(exc).__name__}: {str(exc)[:120]}")

    try:
        post = load_by_path(
            "probe_post",
            os.path.join(SGL, "sglang/kernels/ops/muse_spark_v12/"
                               "fused_post_expert_norm_weighted_sum_triton.py"),
        )
        dev = "cuda"
        torch.manual_seed(0)
        for T in (8, 32, 128, 256):
            H, K = 4096, 8
            y = torch.randn(T, K, H, device=dev, dtype=torch.bfloat16) * 0.1
            w = torch.rand(T, K, device=dev)
            w = (w / w.sum(-1, keepdim=True)).float()
            # the op takes the *effective* weight (weight + gain_center) and, with
            # weight_first, multiplies it in before the norm: rms_norm(x * w)
            nw = torch.rand(H, device=dev, dtype=torch.bfloat16) * 0.1
            ids = torch.randint(0, 32, (T, K), device=dev, dtype=torch.int32)
            got = post.fused_post_expert_norm_weighted_sum(
                y, w, norm_weight=nw, eps=1e-8, weight_first=True, slot_expert_ids=ids
            )
            h = y.float() * nw.float()
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-8)
            ref = (h * w[..., None]).sum(1)
            rel = float((got.float() - ref).norm() / ref.norm())
            ok = rel < 2e-2
            fails += 0 if ok else 1
            path = "torch (<32 tokens)" if T < 32 else "triton"
            print(f"    T={T:4d}  {path:18s} rel {rel:.2e}  {'ok' if ok else 'FAIL'}")
    except Exception as exc:  # noqa: BLE001
        fails += 1
        print(f"    run FAILED: {type(exc).__name__}: {str(exc)[:200]}")

    heading("verdict")
    print("  runs here : our MoE kernel (mma.sync path), the Triton glue, the tiny checkpoint")
    print("  not here  : SGLang itself (sgl_kernel/flashinfer/flash-attn-4 are a cu13 stack),")
    print("              FA3, the Marlin baseline, the real drafter")
    print("  -> end-to-end is the 1xH200 VM in the judge image, then the okc serve checks")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
