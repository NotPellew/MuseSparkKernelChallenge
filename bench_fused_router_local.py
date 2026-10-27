"""Local 5070 Ti bench: fused router paths vs current 2× mm hi+lo.

Times CUDA-graph replays (judge-like). Does NOT call okc.
"""

from __future__ import annotations

import math
import statistics
import time

import torch

from fused_router_triton import gemm_bf16xfp32, gemm_bf16xfp32_packed
from reference import generate_weights, generate_input, check_implementation, LAYERS


def split_hi_lo(router: torch.Tensor):
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    hi_t = hi.t().contiguous()
    lo_t = lo.t().contiguous()
    packed = torch.cat([hi_t, lo_t], dim=1).contiguous()
    return hi_t, lo_t, packed


def two_mm(x, hi_t, lo_t):
    acc = torch.mm(x, hi_t, out_dtype=torch.float32)
    acc = acc + torch.mm(x, lo_t, out_dtype=torch.float32)
    return acc


@torch.inference_mode()
def cuda_graph_time(fn, warmup=50, reps=200) -> float:
    for _ in range(10):
        fn()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
        with torch.cuda.graph(g):
            fn()
    torch.cuda.current_stream().wait_stream(s)

    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()

    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(times)


def main():
    device = "cuda"
    print(f"device: {torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability()}")
    weights = generate_weights(5151, device=device)
    router = weights["router"]
    hi_t, lo_t, packed = split_hi_lo(router)
    n = LAYERS["router"][0]

    print("\n=== Correctness ===")
    all_ok = True
    for m in [16, 32, 128, 256, 9]:
        data = generate_input(m, "router", seed=42 + m, device=device)
        x = data["x"]
        y2 = two_mm(x, hi_t, lo_t)
        y_tri = gemm_bf16xfp32(x, hi_t, lo_t)
        y_pack = gemm_bf16xfp32_packed(x, packed, n)
        ok2, _ = check_implementation(data, y2, weights)
        ok_t, msg_t = check_implementation(data, y_tri, weights)
        ok_p, msg_p = check_implementation(data, y_pack, weights)
        e_t = float((y_tri - y2).norm() / y2.norm().clamp(min=1e-12))
        e_p = float((y_pack - y2).norm() / y2.norm().clamp(min=1e-12))
        print(
            f"m={m:4d}  2mm={'PASS' if ok2 else 'FAIL'}  "
            f"triton={'PASS' if ok_t else 'FAIL'}(Δ={e_t:.1e})  "
            f"packed={'PASS' if ok_p else 'FAIL'}(Δ={e_p:.1e})"
        )
        if not (ok2 and ok_t and ok_p):
            all_ok = False
            if not ok_t:
                print(" ", msg_t)
            if not ok_p:
                print(" ", msg_p)

    print("\n=== CUDA-graph timing (median µs, local 5070 Ti — NOT H200) ===")
    print(f"{'m':>4}  {'2×mm':>9}  {'triton':>9}  {'packed':>9}  {'tri/2':>7}  {'pck/2':>7}")
    rows = []
    for m in [16, 32, 128, 256]:
        data = generate_input(m, "router", seed=7, device=device)
        x = data["x"].contiguous()
        _ = gemm_bf16xfp32(x, hi_t, lo_t)
        torch.cuda.synchronize()

        t2 = cuda_graph_time(lambda: two_mm(x, hi_t, lo_t))
        tt = cuda_graph_time(lambda: gemm_bf16xfp32(x, hi_t, lo_t))
        tp = cuda_graph_time(lambda: gemm_bf16xfp32_packed(x, packed, n))
        print(f"{m:4d}  {t2:9.2f}  {tt:9.2f}  {tp:9.2f}  {tt/t2:7.3f}  {tp/t2:7.3f}")
        rows.append(dict(m=m, t2=t2, tt=tt, tp=tp, r_tri=tt / t2, r_pack=tp / t2))

    print("\n=== Verdict ===")
    for r in rows:
        best = min(r["r_pack"], r["r_tri"])
        which = "packed" if r["r_pack"] <= r["r_tri"] else "triton"
        print(f"m={r['m']}: best fused/2mm={best:.3f} ({(1-best)*100:+.1f}% vs 2×mm) via {which}")

    pack_ratios = [r["r_pack"] for r in rows]
    clear_pack = sum(1 for b in pack_ratios if b <= 0.95)
    mean_pack = statistics.mean(pack_ratios)
    geo_pack = math.exp(sum(math.log(1.0 / b) for b in pack_ratios) / len(pack_ratios))
    # Triton is slower locally — not a candidate
    clear_tri = sum(1 for r in rows if r["r_tri"] <= 0.95)

    # Promising only if packed clearly wins ≥5% on ≥2 shapes AND mean improves
    # AND we believe H200 transfer is plausible (same torch.mm backend family).
    # Extra: m=16 is a scored decode shape — if packed LOSES there, geo may wash out.
    promising = clear_pack >= 2 and mean_pack <= 0.97 and pack_ratios[0] <= 1.05

    print(f"packed: shapes≥5% win={clear_pack}/4 mean_ratio={mean_pack:.3f} "
          f"router-geo={geo_pack:.3f}×  m16_ratio={pack_ratios[0]:.3f}")
    print(f"triton: shapes≥5% win={clear_tri}/4 (local naive tiles — not competitive)")
    print(f"correctness_all_ok={all_ok}")
    # Overall problem geo-mean impact estimate: router is ~1/5 of layer times per load,
    # and only m>8 loads use hi+lo. Even 10% router win → ~1–2% problem geo — inside CI.
    print("NOTE: even a clean local packed win may be ≤CI on H200 problem geo-mean "
          "(router is a small slice of the load). Prefer NOT burning a check unless "
          "router-only profiles later show clear headroom.")
    print("PROMISING" if promising else "NOT_PROMISING")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
