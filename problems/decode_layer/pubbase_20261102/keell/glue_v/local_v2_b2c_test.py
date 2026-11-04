#!/usr/bin/env python3
"""Local (RTX 5070 Ti, sm_120) test of V2 (cand_keell_p3_sow6_v2.py): boundary 2 at T <= 8 on b2c. NOT an H200 test,
never a timing.

The device code under test is cut VERBATIM from the generated file's _GRAFT_GLUE_CUDA (glue_cluster_boundary and its
helpers); only the tvm-ffi host shim is replaced by a torch one (same GlueArgs, same template arguments, same 8-CTA
cluster + PDL launch) and the build targets sm_120 instead of sm_90a (same nvcc flags otherwise, --fmad=false).

  B1  b2c vs the file's own Triton _boundary2 (the kernel V2 replaces at T <= 8; NU = 8192, S = 1) on the same
      inputs: s2 (FP32) and out (BF16) differences, at T = 1, 2, 4, 8 (rows = 1 uses PRELOADED_BASE = false, rows > 1
      true: both instantiations b2c can launch), zero tail (the judge's identity all-gather) and nonzero tail (serving).
  B2  both vs an FP64 emulation of the reference boundary with the file's BF16 boundaries; the BF16 rounding of
      bf16(f) * bf16(1 + w) before the sum of squares is exact in FP32, so that intermediate must agree bitwise.
  B3  CUDA-graph replays (changing inputs, queued, no syncs) bit-identical to eager (no float atomics in b2c).
  D1  dispatch: the V2 file's _graft_after_attention tail takes b2c for the T <= 8 [1, T, 8192] gather buffer and the
      parent (p3_sow6) takes Triton; _graft_boundary's fallbacks (FP32 / split / 1024-wide branch) unchanged.

  OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_MEM=8G dev/gpurun .venv-judge/bin/python \
      problems/decode_layer/pubbase_20261102/keell/glue_v/local_v2_b2c_test.py
"""
import hashlib
import importlib.util
import json
import os
import sys
import time

os.environ.setdefault("CUDA_HOME", "/tmp/okc_cuda_slot")
os.environ["PATH"] = "/tmp/okc_cuda_slot/bin:" + os.environ.get("PATH", "")
os.environ.setdefault("MAX_JOBS", "1")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/glue_v_ext_local")

import torch  # noqa: E402
from torch.utils.cpp_extension import load_inline  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
KEELL = os.path.dirname(HERE)
V2 = os.path.join(KEELL, "cand_keell_p3_sow6_v2.py")
BASEF = os.path.join(KEELL, "cand_keell_p3_sow6.py")
HIDDEN = 8192


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_glue(src):
    a = src.index("struct GlueArgs {")
    body = src[a:]
    body = body.replace("using TV = tvm::ffi::TensorView;", "")
    old = "auto s=(cudaStream_t)TVMFFIEnvGetStream(stream.device().device_type,stream.device().device_id);"
    assert body.count(old) == 2
    body = body.replace(old, "auto s=(cudaStream_t)at::cuda::getCurrentCUDAStream();")
    head = ("#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_runtime.h>\n"
            "#include <cuda_bf16.h>\n#include <cooperative_groups.h>\n#include <stdexcept>\n#include <stdint.h>\n"
            "namespace cg = cooperative_groups;\nusing BF = __nv_bfloat16;\nusing TV = torch::Tensor;\n")
    cuda = head + body
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    tag = hashlib.md5(cuda.encode()).hexdigest()[:10]
    cpp = ("#include <torch/extension.h>\nusing TV = torch::Tensor;\n"
           "void b1(TV branch,TV stream,TV pre,TV alpha,TV beta,TV out,TV next,TV router,bool write_router);\n"
           "void b2c(TV branch,TV stream,TV post,TV pre,TV alpha,TV beta,TV out,TV next);\n")
    return load_inline(name=f"glue_v2_local_{tag}_sm{arch}", cpp_sources=cpp, cuda_sources=cuda,
                       functions=["b1", "b2c"],
                       extra_cuda_cflags=["-O3", "-std=c++20", "--expt-relaxed-constexpr", "--fmad=false",
                                          f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo"],
                       verbose=False)


def gates(gate):
    gw = gate.float() / 0.3
    beta = torch.sigmoid(gw)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-gw) * (1. + beta), min=1.e-3)).contiguous()
    return alpha, beta.contiguous()


def bf(x):
    return x.to(torch.bfloat16).float()


def emulate(P, s1, wpost, wnext, gate):
    """FP64 boundary with the file's BF16 boundaries (Triton _boundary2 / b2c semantics)."""
    gp = bf(wpost.float() + 1).double()
    gn = bf(wnext.float() + 1).double()
    f = bf(P.float()).double()
    fb = bf((f * gp).float()).double()          # exact product of two BF16 values, one RN
    r1 = torch.rsqrt((fb * fb).mean(-1, keepdim=True) + 1e-8)
    n = bf((fb * r1).float()).double()
    w = gate.double() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1 + beta), min=1e-3))
    s2 = alpha * s1.double() + beta * n
    h = s2 * torch.rsqrt((s2 * s2).mean(-1, keepdim=True) + 1e-5) * gn
    return fb, s2, h


def main():
    t0 = time.time()
    torch.manual_seed(0)
    dev = "cuda"
    m2 = load(V2, "keell_v2_local")
    ext = build_glue(m2._GRAFT_GLUE_CUDA)
    res = {"file": os.path.basename(V2), "md5": hashlib.md5(open(V2, "rb").read()).hexdigest(),
           "gpu": torch.cuda.get_device_name(), "cases": []}
    worst = {"s2_rel_vs_triton": 0.0, "out_ulp_gt1_vs_triton": 0, "out_rel_l2_vs_fp64_b2c": 0.0,
             "out_rel_l2_vs_fp64_triton": 0.0}
    gen = torch.Generator(device=dev).manual_seed(1234)
    for seed in range(3):
        wpost = (0.1 * torch.randn(HIDDEN, generator=gen, device=dev)).to(torch.bfloat16)
        wnext = (0.1 * torch.randn(HIDDEN, generator=gen, device=dev)).to(torch.bfloat16)
        gate = (0.3 * torch.randn(HIDDEN, generator=gen, device=dev)).to(torch.bfloat16)
        g = {}
        g["alpha2"], g["beta2"] = gates(gate)
        g["post2"] = (wpost.float() + 1).to(torch.bfloat16).contiguous()
        g["pre2"] = (wnext.float() + 1).to(torch.bfloat16).contiguous()
        for T in (1, 2, 4, 8):
            for tail in ("zero", "nonzero", "huge"):
                P = (0.5 * torch.randn(T, HIDDEN, generator=gen, device=dev)).to(torch.bfloat16)
                if tail == "zero":
                    P[:, 1024:] = 0
                elif tail == "huge":
                    P[:, 1024:] *= 300.0
                s1 = (torch.randn(T, HIDDEN, generator=gen, device=dev) + 0.7).contiguous()
                # b2c
                s2c = torch.empty(T, HIDDEN, device=dev)
                outc = torch.empty(T, HIDDEN, device=dev, dtype=torch.bfloat16)
                ext.b2c(P, s1, g["post2"], g["pre2"], g["alpha2"], g["beta2"], outc, s2c)
                # Triton _boundary2 of the file (NU = 8192, S = 1), as the parent launches it at T <= 8
                s2t = torch.empty(T, HIDDEN, device=dev)
                outt = torch.empty(T, HIDDEN, device=dev, dtype=torch.bfloat16)
                m2._boundary2[(T,)](P.view(1, T, HIDDEN), 1, T, HIDDEN, s1, gate, gate, wpost, wnext, s2t, outt,
                                    num_warps=16, USE_PDL=True, launch_pdl=True)
                torch.cuda.synchronize()
                fb, s2e, he = emulate(P, s1, wpost, wnext, gate)
                rel_s2 = ((s2c.double() - s2t.double()).abs().max() / s2t.double().abs().max()).item()
                ulp = (outc.view(torch.int16).int() - outt.view(torch.int16).int()).abs()
                ulp_gt1 = int((ulp > 1).sum())
                def rl2(a, b):
                    return (torch.linalg.vector_norm(a.double() - b, dim=-1) / torch.linalg.vector_norm(b, dim=-1)).max().item()
                rc, rt = rl2(outc, he), rl2(outt, he)
                rs2c, rs2t = rl2(s2c, s2e), rl2(s2t, s2e)
                case = {"seed": seed, "T": T, "tail": tail, "s2_maxrel_b2c_vs_triton": rel_s2,
                        "out_ulp_max": int(ulp.max()), "out_ulp_gt1": ulp_gt1,
                        "out_frac_differ": float((ulp > 0).float().mean()),
                        "out_rel_l2_b2c_vs_fp64": rc, "out_rel_l2_triton_vs_fp64": rt,
                        "s2_rel_l2_b2c_vs_fp64": rs2c, "s2_rel_l2_triton_vs_fp64": rs2t}
                res["cases"].append(case)
                worst["s2_rel_vs_triton"] = max(worst["s2_rel_vs_triton"], rel_s2)
                worst["out_ulp_gt1_vs_triton"] += ulp_gt1
                worst["out_rel_l2_vs_fp64_b2c"] = max(worst["out_rel_l2_vs_fp64_b2c"], rc)
                worst["out_rel_l2_vs_fp64_triton"] = max(worst["out_rel_l2_vs_fp64_triton"], rt)
    # B3: graph replays
    T = 8
    Ps = [(0.5 * torch.randn(T, HIDDEN, generator=gen, device=dev)).to(torch.bfloat16) for _ in range(6)]
    S1s = [torch.randn(T, HIDDEN, generator=gen, device=dev) for _ in range(6)]
    Pin = torch.empty_like(Ps[0]); S1in = torch.empty_like(S1s[0])
    s2g = torch.empty(T, HIDDEN, device=dev); outg = torch.empty(T, HIDDEN, device=dev, dtype=torch.bfloat16)
    eager = []
    for P, s1 in zip(Ps, S1s):
        s2e_ = torch.empty(T, HIDDEN, device=dev); oe = torch.empty(T, HIDDEN, device=dev, dtype=torch.bfloat16)
        ext.b2c(P, s1, g["post2"], g["pre2"], g["alpha2"], g["beta2"], oe, s2e_)
        eager.append((s2e_.clone(), oe.clone()))
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        Pin.copy_(Ps[0]); S1in.copy_(S1s[0])
        ext.b2c(Pin, S1in, g["post2"], g["pre2"], g["alpha2"], g["beta2"], outg, s2g)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ext.b2c(Pin, S1in, g["post2"], g["pre2"], g["alpha2"], g["beta2"], outg, s2g)
    mism = 0
    outs = []
    for r in range(240):
        i = r % 6
        Pin.copy_(Ps[i]); S1in.copy_(S1s[i])
        graph.replay()
        outs.append((i, s2g.clone(), outg.clone()))
    torch.cuda.synchronize()
    for i, a, b in outs:
        if not (torch.equal(a, eager[i][0]) and torch.equal(b, eager[i][1])):
            mism += 1
    res["graph_replays"] = {"replays": len(outs), "mismatches": mism}
    # D1: dispatch through _graft_boundary with a recording glue module (no tvm-ffi here)
    calls = []

    class Rec:
        def b2c(self, *a):
            calls.append(("b2c", tuple(a[0].shape)))

        def b1(self, *a):
            calls.append(("b1", tuple(a[0].shape)))

    disp = {}
    for name, path in (("v2", V2), ("p3_sow6", BASEF)):
        mod = load(path, "keell_disp_" + name)
        mod._graft_glue_module = lambda: Rec()
        src = open(path).read()
        disp[name] = {"tail_has_T8_shortcut": "if T <= 8 or not _graft_boundary(P, S, T, s1, state, True, s2, out, nu=nu):" in src}
        st = {"graft": g}
        rows = {}
        for T in (1, 8):
            G = torch.zeros(8, HIDDEN, device=dev, dtype=torch.bfloat16)
            s1 = torch.randn(T, HIDDEN, device=dev); s2o = torch.empty(T, HIDDEN, device=dev)
            o = torch.empty(T, HIDDEN, device=dev, dtype=torch.bfloat16)
            calls.clear()
            ok = mod._graft_boundary(G[:T].view(1, T, HIDDEN), 1, T, s1, st, True, s2o, o, nu=HIDDEN)
            rows[f"T{T}_gather_bf16"] = [ok, list(calls)]
            calls.clear()
            ok = mod._graft_boundary(torch.zeros(1, T, HIDDEN, device=dev), 1, T, s1, st, True, s2o, o, nu=HIDDEN)
            rows[f"T{T}_fp32"] = [ok, list(calls)]
            calls.clear()
            ok = mod._graft_boundary(torch.zeros(1, T, 1024, device=dev, dtype=torch.bfloat16), 1, T, s1, st, True, s2o, o, nu=1024)
            rows[f"T{T}_1024"] = [ok, list(calls)]
            calls.clear()
            ok = mod._graft_boundary(torch.zeros(2, T, HIDDEN, device=dev, dtype=torch.bfloat16), 2, T, s1, st, True, s2o, o, nu=HIDDEN)
            rows[f"T{T}_split2"] = [ok, list(calls)]
        disp[name]["graft_boundary"] = rows
    res["dispatch"] = disp
    d_ok = (not disp["v2"]["tail_has_T8_shortcut"] and disp["p3_sow6"]["tail_has_T8_shortcut"]
            and all(disp["v2"]["graft_boundary"][f"T{T}_gather_bf16"][0] is True
                    and disp["v2"]["graft_boundary"][f"T{T}_gather_bf16"][1] == [("b2c", (T, HIDDEN))]
                    and disp["v2"]["graft_boundary"][f"T{T}_fp32"][0] is False
                    and disp["v2"]["graft_boundary"][f"T{T}_1024"][0] is False
                    and disp["v2"]["graft_boundary"][f"T{T}_split2"][0] is False for T in (1, 8)))
    res["worst"] = worst
    res["verdict"] = {
        "B1_s2_maxrel_vs_triton_le_1e-5": worst["s2_rel_vs_triton"] <= 1e-5,
        "B1_out_ulp_gt1_zero": worst["out_ulp_gt1_vs_triton"] == 0,
        "B2_b2c_vs_fp64_not_worse_than_triton_x1.5": worst["out_rel_l2_vs_fp64_b2c"] <= 1.5 * worst["out_rel_l2_vs_fp64_triton"] + 1e-6,
        "B3_graph_bitwise": mism == 0,
        "D1_dispatch": d_ok,
    }
    res["seconds"] = round(time.time() - t0, 1)
    out = os.path.join(HERE, "local_v2_b2c_test.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({"worst": worst, "graph": res["graph_replays"], "verdict": res["verdict"]}, indent=1))
    print("PASS" if all(res["verdict"].values()) else "FAIL")


if __name__ == "__main__":
    main()
