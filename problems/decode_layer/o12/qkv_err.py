"""Is the layer's qkv GEMM output correctly rounded? For T in a list: the plan's qkv choice, then rel error of its
bf16 output vs bf16(FP32 x @ W^T), the fraction of elements that differ from the correctly rounded value, and the
max error in ulps. Also F.linear (cuBLAS) with and without reduced-precision reduction.
usage: python qkv_err.py <cand.py> T1,T2,..."""
import sys

import torch

sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/o12")
sys.argv, _argv = sys.argv[:1] + [sys.argv[1], "batch 1, ctx 10, layer full", "0", "0", "/dev/null"], sys.argv
import route_num as rn  # noqa: E402

R, mod, state, weights = rn.R, rn.mod, rn.state, rn.weights
Wq = state["qkv_gate"]
print("allow_bf16_reduced_precision_reduction", torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)


def report(tag, y, ref32):
    rb = ref32.to(torch.bfloat16)
    diff = (y.float() != rb.float())
    ulp = (rb.float().abs() * 2.0 ** -7).clamp(min=1e-30)
    e = ((y.float() - ref32).abs() / ulp).max()
    print(f"  {tag:28s} rel L2 vs fp32 {float((y.float() - ref32).norm() / ref32.norm()):.3e} (bf16 rounding "
          f"{float((rb.float() - ref32).norm() / ref32.norm()):.3e}); elements != rn(fp32) {float(diff.float().mean()):.4f};"
          f" max err {float(e):.2f} bf16-ulps")


for T in [int(t) for t in _argv[2].split(",")]:
    g = torch.Generator(device="cuda").manual_seed(T)
    x = R._rms(torch.randn((T, R.HIDDEN), device="cuda", generator=g)).to(torch.bfloat16)
    ref32 = x.float() @ Wq.float().T
    plan = mod._plan_for(state, T)
    print(f"T{T} plan qkv {plan['qkv']}")
    y = mod._gemm(x, Wq, plan["qkv"], state, plan["pdl"])
    torch.cuda.synchronize()
    report("plan", y, ref32)
    for red in (True, False):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = red
        report(f"F.linear reduced={red}", torch.nn.functional.linear(x, Wq), ref32)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
