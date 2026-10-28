"""Bit-exactness of the T >= 128 glue arms against np2b's own Triton kernels (same process, same num_warps).

Compares _boundary1 / _route / _boundary2 to the lt2 / lt4 kernels and to _boundary1 launched with maxnreg=64.
A num_warps=8 launch is printed only: fewer warps change the reduction tree, so it is not an arm.
Fails if any scored-path arm differs by a single bit. usage: python3 .../gluelt_check.py
"""
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "v_gluelt.py")


def load():
    spec = importlib.util.spec_from_file_location("v_gluelt", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def regs(fn):
    dev = torch.cuda.current_device()
    cache = fn.device_caches[dev][0]
    return [(k.n_regs, k.n_spills) for k in cache.values()]


def report(name, a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        print(f"  {name}: SHAPE {tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}", flush=True)
        return False
    view = torch.int16 if a.element_size() == 2 else torch.int32
    n = int((a.view(view) != b.view(view)).sum())
    if a.dtype.is_floating_point:
        mx = float((a.float() - b.float()).abs().max())
    else:
        mx = 0.0
    print(f"  {name}: equal={n == 0} differing_elems={n} max_abs={mx:.3e}", flush=True)
    return n == 0


def main():
    if not torch.cuda.is_available():
        print("NO CUDA")
        return 2
    mod = load()
    dev = "cuda"
    g = torch.Generator(device=dev)
    g.manual_seed(1234)
    ok = True

    def pair_b1(T, pdt, other, grid_b, extra_b, label):
        nonlocal ok
        print("compiling", label, flush=True)
        P = torch.randn(1, T, 8192, generator=g, device=dev, dtype=torch.float32)
        if pdt == torch.bfloat16:
            P = P.to(torch.bfloat16)
        stream = torch.randn(T, 8192, generator=g, device=dev)
        gate = torch.randn(8192, generator=g, device=dev).to(torch.bfloat16)
        gg = torch.randn(8192, generator=g, device=dev).to(torch.bfloat16)

        def run(fn, grid, extra):
            s1 = torch.full((T, 8192), float("nan"), device=dev)
            h = torch.full((T, 8192), float("nan"), device=dev, dtype=torch.bfloat16)
            fn[grid](P, 1, T, stream, gate, gate, gg, s1, h, USE_PDL=False, num_warps=16, **extra)
            torch.cuda.synchronize()
            return s1, h, fn

        a, ha, fa = run(mod._boundary1, (T,), {})
        b, hb, fb = run(other, grid_b, extra_b)
        print(f"{label} regs base {regs(fa)} other {regs(fb)}", flush=True)
        ok = report(label + " s1", a, b) and ok
        ok = report(label + " h", ha, hb) and ok
        if not ok:
            print("FAIL", label, flush=True)
            return False
        return True

    tests = [
        (128, torch.float32, mod._boundary1_lt2, (64,), {}, "b1 fp32 t2"),
        (128, torch.bfloat16, mod._boundary1_lt2, (64,), {}, "b1 bf16 t2"),
        (256, torch.bfloat16, mod._boundary1_lt2, (128,), {}, "b1 bf16 t2 T256"),
        (128, torch.float32, mod._boundary1_lt4, (32,), {}, "b1 fp32 t4"),
        (128, torch.bfloat16, mod._boundary1_lt4, (32,), {}, "b1 bf16 t4"),
        (128, torch.float32, mod._boundary1, (128,), {"maxnreg": 64}, "b1 fp32 occ"),
        (128, torch.bfloat16, mod._boundary1, (128,), {"maxnreg": 64}, "b1 bf16 occ"),
    ]
    for T, pdt, fn, grid, extra, label in tests:
        if not pair_b1(T, pdt, fn, grid, extra, label):
            return 1

    print("boundary1 num_warps=8 diagnostic (not an arm)", flush=True)
    P = torch.randn(1, 128, 8192, generator=g, device=dev)
    stream = torch.randn(128, 8192, generator=g, device=dev)
    gate = torch.randn(8192, generator=g, device=dev).to(torch.bfloat16)
    gg = torch.randn(8192, generator=g, device=dev).to(torch.bfloat16)
    s16 = torch.empty(128, 8192, device=dev)
    s8 = torch.empty_like(s16)
    h16 = torch.empty(128, 8192, device=dev, dtype=torch.bfloat16)
    h8 = torch.empty_like(h16)
    mod._boundary1[(128,)](P, 1, 128, stream, gate, gate, gg, s16, h16, USE_PDL=False, num_warps=16)
    mod._boundary1[(128,)](P, 1, 128, stream, gate, gate, gg, s8, h8, USE_PDL=False, num_warps=8)
    torch.cuda.synchronize()
    report("b1 warps8 s1 (info)", s16, s8)

    print("route", flush=True)

    def pair_rt(T, nt, permuted, label):
        nonlocal ok
        P = torch.randn(1, T, 4608, generator=g, device=dev)
        bias = torch.randn(256, generator=g, device=dev)
        gpre = torch.randn(4096, generator=g, device=dev).to(torch.bfloat16)
        ls = torch.zeros(1, dtype=torch.int32, device=dev)
        xdt = torch.float16 if permuted else torch.bfloat16

        def run(fn, grid):
            ids = torch.full((T, 8), -2, dtype=torch.int32, device=dev)
            lids = torch.full((T, 8), -2, dtype=torch.int32, device=dev)
            wts = torch.full((T, 8), float("nan"), device=dev)
            xm = torch.full((T, 4096), float("nan"), device=dev, dtype=xdt)
            fn[grid](P, 1, T, bias, gpre, ids, wts, xm, ls, lids, PERMUTED=permuted,
                     USE_PDL=False, num_warps=8)
            torch.cuda.synchronize()
            return ids, lids, wts, xm, fn

        a = run(mod._route, (T,))
        b = run(mod._route_lt2 if nt == 2 else mod._route_lt4, (T // nt,))
        print(f"{label} regs base {regs(a[-1])} other {regs(b[-1])}", flush=True)
        for name, x, y in zip(("ids", "lids", "wts", "x"), a[:-1], b[:-1]):
            ok = report(label + " " + name, x, y) and ok
        if not ok:
            print("FAIL", label, flush=True)
            return False
        return True

    for label, T, nt, perm in (
        ("rt t2 plain", 128, 2, False),
        ("rt t2 perm", 128, 2, True),
        ("rt t4 plain", 128, 4, False),
        ("rt t4 plain T256", 256, 4, False),
    ):
        if not pair_rt(T, nt, perm, label):
            return 1

    print("boundary2", flush=True)

    def pair_b2(T, pdt, nt, label):
        nonlocal ok
        P = torch.randn(1, T, 8192, generator=g, device=dev, dtype=torch.float32)
        if pdt == torch.bfloat16:
            P = P.to(torch.bfloat16)
        s1 = torch.randn(T, 8192, generator=g, device=dev)
        gate = torch.randn(8192, generator=g, device=dev).to(torch.bfloat16)
        gp = torch.randn(8192, generator=g, device=dev).to(torch.bfloat16)
        gn = torch.randn(8192, generator=g, device=dev).to(torch.bfloat16)

        def run(fn, grid):
            s2 = torch.full((T, 8192), float("nan"), device=dev)
            out = torch.full((T, 8192), float("nan"), device=dev, dtype=torch.bfloat16)
            fn[grid](P, 1, T, 8192, s1, gate, gate, gp, gn, s2, out, USE_PDL=False, num_warps=16)
            torch.cuda.synchronize()
            return s2, out, fn

        a = run(mod._boundary2, (T,))
        b = run(mod._boundary2_lt2 if nt == 2 else mod._boundary2_lt4, (T // nt,))
        print(f"{label} regs base {regs(a[-1])} other {regs(b[-1])}", flush=True)
        ok = report(label + " s2", a[0], b[0]) and ok
        ok = report(label + " out", a[1], b[1]) and ok
        if not ok:
            print("FAIL", label, flush=True)
            return False
        return True

    for label, T, pdt, nt in (
        ("b2 fp32 t2", 128, torch.float32, 2),
        ("b2 bf16 t2", 128, torch.bfloat16, 2),
        ("b2 bf16 t4", 256, torch.bfloat16, 4),
    ):
        if not pair_b2(T, pdt, nt, label):
            return 1

    print("helper gate T=32 (t2 must stay on the 1-token kernel)", flush=True)
    os.environ["NP_GLUELT"] = "t2"
    T = 32
    P = torch.randn(1, T, 8192, generator=g, device=dev)
    stream = torch.randn(T, 8192, generator=g, device=dev)
    gate = torch.randn(8192, generator=g, device=dev).to(torch.bfloat16)
    gg = torch.randn(8192, generator=g, device=dev).to(torch.bfloat16)
    s_a = torch.empty(T, 8192, device=dev)
    s_b = torch.empty_like(s_a)
    h_a = torch.empty(T, 8192, device=dev, dtype=torch.bfloat16)
    h_b = torch.empty_like(h_a)
    mod._boundary1[(T,)](P, 1, T, stream, gate, gate, gg, s_a, h_a, USE_PDL=False, num_warps=16)
    mod._gluelt_b1(P, 1, T, stream, gate, gg, s_b, h_b)
    torch.cuda.synchronize()
    ok = report("gate T32 s1", s_a, s_b) and ok
    ok = report("gate T32 h", h_a, h_b) and ok
    print("GLUELT CHECK", "OK" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
