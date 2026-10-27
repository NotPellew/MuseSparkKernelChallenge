"""Local smoke of the r12 cuBLASLt lab module. Correctness only (sm_120 is not the judge).

Builds the same source the lab embeds, runs one heuristic GEMM per layout against F.linear,
then a poisoned CUDA-graph replay. A rejected algorithm is printed and skipped. A launched
GEMM that is non-finite or far from F.linear fails the process.

usage: CUDA_HOME=/usr/local/cuda-13.4 dev/gpurun .venv-judge/bin/python dev/r12/smoke_lt.py
"""
import hashlib
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-13.4")

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
lt = open(os.path.join(ROOT, "dev", "r10", "lt_r10.py")).read()
mark = '_LT_SRC = r"""'
i = lt.index(mark) + len(mark)
src = lt[i:lt.index('"""', i)]
decl = (
    "torch::Tensor lt_algos(int64_t M, int64_t N, int64_t K, int64_t wt, int64_t nreq, int64_t ws_max);\n"
    "torch::Tensor lt_algo_attrs(torch::Tensor algo);\n"
    "torch::Tensor lt_algo_build(int64_t M, int64_t N, int64_t K, int64_t wt, torch::Tensor attrs);\n"
    "void lt_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor algo, torch::Tensor ws, "
    "int64_t wt);")
tag = hashlib.sha1(src.encode()).hexdigest()[:12]
print(f"building okc_ltlab_{tag}", flush=True)
mod = load_inline(name=f"okc_ltlab_{tag}", cpp_sources=[decl, src], with_cuda=True,
                  functions=["lt_algos", "lt_algo_attrs", "lt_algo_build", "lt_gemm"], verbose=False)
print("built", flush=True)

WS = 192 * 2**20
fails = 0


def check(name, y, ref):
    global fails
    if not bool(torch.isfinite(y).all()):
        print(f"FAIL {name} non-finite", flush=True)
        fails += 1
        return
    err = float((y.double() - ref.double()).norm() / ref.double().norm().clamp(min=1e-30))
    print(f"{name} rel {err:.3e}", flush=True)
    if err > 1e-2:
        print(f"FAIL {name} err", flush=True)
        fails += 1


def once(m, n, k, wt):
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    wm = w if wt == 0 else w.t().contiguous()
    y = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    ref = F.linear(x, w)
    algos = mod.lt_algos(m, n, k, wt, 8, WS)
    print(f"heur wt={wt} rows={int(algos.shape[0])}", flush=True)
    launched = False
    for row in range(min(int(algos.shape[0]), 4)):
        blob = algos[row].cpu().contiguous()
        attrs = [int(v) for v in mod.lt_algo_attrs(blob).tolist()]
        need = int(blob.view(torch.int64)[8].item())
        print(f"  try {attrs} ws={need}", flush=True)
        if need > WS:
            continue
        ws = torch.empty(WS, dtype=torch.uint8, device="cuda")
        try:
            mod.lt_gemm(x, wm, y, blob, ws, wt)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            print(f"  launch {type(e).__name__}: {str(e)[:120]}", flush=True)
            torch.cuda.synchronize()
            continue
        check(f"eager wt={wt} id={attrs[0]}", y, ref)
        launched = True

        def fn(blob=blob, wm=wm, wt=wt, ws=ws):
            mod.lt_gemm(x, wm, y, blob, ws, wt)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
            fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        y.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        check(f"graph wt={wt}", y, ref)
        # one split-K rebuild of this algo
        mutated = attrs[:]
        mutated[2], mutated[3] = 4, 1
        built = mod.lt_algo_build(m, n, k, wt, torch.tensor(mutated, dtype=torch.int64))
        print(f"  splitk4 numel={int(built.numel())}", flush=True)
        if built.numel() == 72 and int(built.view(torch.int64)[8].item()) <= WS:
            mod.lt_gemm(x, wm, y, built.cpu().contiguous(), ws, wt)
            torch.cuda.synchronize()
            check(f"splitk wt={wt}", y, ref)
        del g
        break
    if not launched:
        print(f"NOTE wt={wt}: no heuristic algo launched on this GPU", flush=True)


once(128, 2304, 8192, 0)
once(128, 2304, 8192, 1)
# The frozen qkv128 config. sm_120 may reject it; H200 accepted it.
frozen = (66, 28, 4, 2, 0, 0, 35, 0, 4)
built = mod.lt_algo_build(128, 2304, 8192, 1, torch.tensor(frozen, dtype=torch.int64))
print(f"frozen qkv128 wt=1 numel={int(built.numel())}", flush=True)
print("SMOKE", "FAIL" if fails else "OK", flush=True)
raise SystemExit(1 if fails else 0)
