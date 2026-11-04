#!/usr/bin/env python3
"""Local (RTX 5070 Ti, sm_120) test of V4 (cand_keell_p3_sow6_v4.py): the CUDA route kernel at T <= 8. NOT an H200
test, never a timing.

The CUDA under test is the generated file's own _ROUTER_FP32_CUDA (router GEMV + np_route_kernel), built with the file's
binding (same cpp / functions) for sm_120; NP_RT_TREE=120 selects Triton's sm_120 sum-of-squares order (identity vs this
GPU's Triton), NP_RT_TREE=90 is the H200 build's order (the file's default).

  K0  source: the helper block is make_p3_sow3.py's L2 block verbatim (tree macro renamed); np_rt_route / np_rt_norm differ
      from L2's rt_route / rt_norm only in input / output plumbing (printed diff, arithmetic lines identical).
  I1  tree-120 build vs the file's real Triton _graft_route on this GPU: ids, weights, local ids, x bitwise.
  I2  tree-90 build: ids / weights / local ids vs Triton bitwise (no tree in them); x vs the emulator generated from the
      PTX DAG of Triton's sm_90 JIT build of this call (L2's route/graft_route_sm90jit.ptx), bitwise; E0: the same
      generator on this GPU's Triton PTX reproduces Triton's x bitwise (validates the generator).
  R1  queued CUDA-graph replays with changing inputs; R2 PDL replays (producer kernels trigger first and write pooled /
      logits late; the route kernel has the programmatic attribute): outputs bit-identical to eager.
  D1  _graft_after_attention (stubs around the route branch) with NP_RT_MAX_T 8 vs 0: same ids / x / weights / local ids
      reach the MoE call, 0 vs 1 Triton _graft_route launches; _np_rt_ok negative cases.
Cases: M = 1..8 x L2's 9 routing kinds (normal, ties, all-equal, bias-only ties, +-0, extreme, empty-local, all-local, odd
local_start) x 3 seeds.

  OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_MEM=8G dev/gpurun .venv-judge/bin/python \
      problems/decode_layer/pubbase_20261102/keell/glue_v/local_v4_route_test.py
"""
import difflib
import hashlib
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
KEELL = os.path.dirname(HERE)
SMALLT = os.path.join(KEELL, "..", "..", "..", "moe_w4a16", "smallt_onelayout_20261102")
sys.path.insert(0, HERE)
sys.path.insert(0, SMALLT)
sys.path.insert(0, os.path.join(SMALLT, "route"))
import local_route_test as LR  # noqa: E402  (sets CUDA_HOME / PATH / TORCH_EXTENSIONS_DIR; case generator, emulator)
import rt_src  # noqa: E402

torch = LR.torch
from torch.utils.cpp_extension import load_inline  # noqa: E402

FILE = os.path.join(KEELL, "cand_keell_p3_sow6_v4.py")
if "--file" in sys.argv:   # e.g. --file cand_keell_p3_sow6_v4b.py (the receipt is named after the file)
    FILE = os.path.join(KEELL, sys.argv[sys.argv.index("--file") + 1])
_bn = os.path.basename(FILE)
STEM = _bn[len("cand_keell_p3_sow6_"):-3] if _bn.startswith("cand_keell_p3_sow6_") else _bn[len("cand_keell_"):-3]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_router(mod, tree):
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    src = mod._ROUTER_FP32_CUDA
    cpp = ('#include <pybind11/pybind11.h>\n#include <stdint.h>\nint router_fp32_launch(int64_t,int64_t,int64_t,int,int64_t);\n'
           'int np_route_launch(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int,int64_t);')
    tag = hashlib.md5((src + cpp + str(tree)).encode()).hexdigest()[:10]
    return load_inline(name=f"np_rt_local_{tag}_t{tree}_sm{arch}", cpp_sources=cpp, cuda_sources=src,
                       functions=["router_fp32_launch", "np_route_launch"], no_implicit_headers=True,
                       with_pytorch_error_handling=False, verbose=False,
                       extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-DNP_RT_TREE={tree}"])


def np_route(ext, c, outs=None):
    M = c["pooled"].shape[0]
    if outs is None:
        outs = (torch.full((M, 8), -7, dtype=torch.int32, device="cuda"), torch.full((M, 8), float("nan"), device="cuda"),
                torch.full((M, 8), -7, dtype=torch.int32, device="cuda"), torch.empty((M, 4096), dtype=torch.bfloat16, device="cuda"))
    ids, wts, lids, xm = outs
    rc = ext.np_route_launch(c["pooled"].data_ptr(), c["logits"].data_ptr(), c["bias"].data_ptr(), c["gpre"].data_ptr(),
                             c["ls"].data_ptr(), ids.data_ptr(), wts.data_ptr(), lids.data_ptr(), xm.data_ptr(), M,
                             torch.cuda.current_stream().cuda_stream)
    assert rc == 0, rc
    return ids, wts, lids, xm


def k0():
    s = open(os.path.join(SMALLT, "make_p3_sow3.py")).read()
    a = s.index("__device__ __forceinline__ float rt_ex2")
    b = s.index("// routing of token t by one warp (after griddepcontrol.wait)")
    helpers_ok = rt_src.L2_HELPERS.replace("NP_RT_TREE", "OKS_RT_TREE") == s[a:b]
    d = s.index("extern __shared__ __align__(1024) unsigned char sow_smem[];\n''', 1),")
    diff = [ln for ln in difflib.unified_diff(s[b:d].splitlines(), rt_src.NP_RT_FUNCS.splitlines(), lineterm="", n=0)
            if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    kern = rt_src.V4_KERNEL
    if "NotPellew V4b (glue_v/make_v4b.py)" in open(FILE).read():   # V4b (also stacked) changes only the scope comment line
        kern = kern.replace("// ---- NotPellew V4 (glue_v/make_v4.py): _graft_route at T <= 8 in CUDA.",
                            "// ---- NotPellew V4b (glue_v/make_v4b.py): _graft_route at T = 1..8 in CUDA.")
    in_file = kern in open(FILE).read()
    return {"helpers_verbatim": helpers_ok, "kernel_text_in_file": in_file, "route_norm_diff_lines": diff}


def graph_replay(ext, cases, eager):
    st = {k: cases[0][k].clone() for k in ("pooled", "logits", "bias", "gpre", "ls")}
    M = st["pooled"].shape[0]
    outs = (torch.empty((M, 8), dtype=torch.int32, device="cuda"), torch.empty((M, 8), device="cuda"),
            torch.empty((M, 8), dtype=torch.int32, device="cuda"), torch.empty((M, 4096), dtype=torch.bfloat16, device="cuda"))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            np_route(ext, st, outs)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        np_route(ext, st, outs)
    torch.cuda.synchronize()
    res = []
    reps = 10 * len(cases)
    for r in range(reps):
        c = cases[r % len(cases)]
        for k in st:
            st[k].copy_(c[k], non_blocking=True)
        gr.replay()
        res.append(tuple(o.clone() for o in outs))
    torch.cuda.synchronize()
    bad = sum(int(not all(LR.beq(a, b) for a, b in zip(o, eager[r % len(cases)]))) for r, o in enumerate(res))
    return reps, bad


def pdl_replay(ext, cases, eager):
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    prod = load_inline(name=f"np_rt_pdl_{hashlib.sha1(LR.T.PDL_SRC.encode()).hexdigest()[:8]}_sm{arch}",
                       cpp_sources="void pdl_copy(torch::Tensor src, torch::Tensor dst, int64_t spin);",
                       cuda_sources=LR.T.PDL_SRC, functions=["pdl_copy"],
                       extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
    src = {k: cases[0][k].clone() for k in ("pooled", "logits")}
    dst = {k: torch.zeros_like(v) for k, v in src.items()}
    fix = {k: cases[0][k].clone() for k in ("bias", "gpre", "ls")}
    M = src["pooled"].shape[0]
    outs = (torch.empty((M, 8), dtype=torch.int32, device="cuda"), torch.empty((M, 8), device="cuda"),
            torch.empty((M, 8), dtype=torch.int32, device="cuda"), torch.empty((M, 4096), dtype=torch.bfloat16, device="cuda"))
    spin = 40000

    def step():
        prod.pdl_copy(src["logits"], dst["logits"], spin)
        prod.pdl_copy(src["pooled"], dst["pooled"], spin)
        np_route(ext, {"pooled": dst["pooled"], "logits": dst["logits"], **fix}, outs)

    def ld(c):
        src["pooled"].copy_(c["pooled"]); src["logits"].copy_(c["logits"])
        fix["bias"].copy_(c["bias"]); fix["gpre"].copy_(c["gpre"]); fix["ls"].copy_(c["ls"])

    ld(cases[0])
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            step()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        step()
    torch.cuda.synchronize()
    res = []
    reps = 6 * len(cases)
    for r in range(reps):
        ld(cases[r % len(cases)])
        gr.replay()
        res.append(tuple(o.clone() for o in outs))
    torch.cuda.synchronize()
    bad = sum(int(not all(LR.beq(a, b) for a, b in zip(o, eager[r % len(cases)]))) for r, o in enumerate(res))
    return reps, bad


class _FakeMoe:
    def __init__(self, cap):
        self.cap = cap

    def okc_set_pdl(self, on):
        pass

    def okc_run(self, w, scratch, x, lids, wts, out, lo, nloc, grid):
        self.cap.append((x.clone(), lids.clone(), wts.clone()))
        out.zero_()


def _ok(mod, T, st, pooled, logits, dt, outs=None):
    """_np_rt_ok of V4 (5 arguments) or V4b (9: + ids, wts, lids, x)"""
    import inspect
    if len(inspect.signature(mod._np_rt_ok).parameters) == 5:
        return mod._np_rt_ok(T, st, pooled, logits, dt)
    if outs is None:
        outs = (torch.empty((T, 8), dtype=torch.int32, device="cuda"), torch.empty((T, 8), device="cuda"),
                torch.empty((T, 8), dtype=torch.int32, device="cuda"), torch.empty((T, 4096), dtype=torch.bfloat16, device="cuda"))
    return mod._np_rt_ok(T, st, pooled, logits, dt, *outs)


def _offset(t):
    """a contiguous copy of t whose data pointer is one element past a 16-byte aligned allocation"""
    buf = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
    v = buf[1:].view(t.shape)
    v.copy_(t)
    return v


def glue_test(mod, ext, cases):
    names = ("dense", "_graft_boundary", "_boundary1", "_boundary2", "_pool_router_fp32", "_np_gather_unpool",
             "_graft_route", "_moe", "NP_RT_MAX_T")
    saved = {k: getattr(mod, k) for k in names}
    cap = {}
    moe_cap = []
    rows, ok = [], True
    try:
        mod.dense = lambda x, wt, T_, state=None, name=None: (torch.zeros(1, device="cuda"), 1)
        mod._graft_boundary = lambda *a, **k: True
        mod._boundary1 = LR._NoLaunch()
        mod._boundary2 = LR._NoLaunch()
        mod._pool_router_fp32 = lambda h, hr, T_, state, ppick: ((cap["pooled"], cap["logits"]), -1)
        mod._np_gather_unpool = lambda m, wu, T_, state: torch.zeros((1, T_, 8192), dtype=torch.bfloat16, device="cuda")
        mod._moe = lambda M=None, state=None: _FakeMoe(moe_cap)
        cnt = LR._Count(saved["_graft_route"])
        mod._graft_route = cnt
        for c in cases:
            M = c["pooled"].shape[0]
            cap["pooled"], cap["logits"] = c["pooled"], c["logits"]
            state = {"moe_pick": {}, "bank": None, "ma_ok": True, "ma_w": None, "ma_scratch": None, "nsm": 70,
                     "bias": c["bias"], "g_preexp": c["gpre"], "o": None, "graft": {}, "mm_pick": {},
                     "unpool_slice": torch.zeros(1, device="cuda"), "unpool": torch.zeros(1, device="cuda"),
                     "gate1": None, "gate2": None, "g_preffn": None, "g_postffn": None, "g_next": None,
                     "router_fp32_ext": ext}
            data = {"stream": torch.zeros((M, 8192), dtype=torch.bfloat16, device="cuda"), "local_start": c["ls"]}
            o_in = torch.zeros((M, 4096), dtype=torch.bfloat16, device="cuda")
            res = {}
            for mx in (0, 8):
                mod.NP_RT_MAX_T = mx
                n0 = cnt.n
                moe_cap.clear()
                _, _, ids = mod._graft_after_attention(data, state, o_in, None, M)
                torch.cuda.synchronize()
                res[mx] = (ids.clone(), [t for tup in moe_cap for t in tup], cnt.n - n0)
            same = torch.equal(res[0][0], res[8][0]) and len(res[0][1]) == len(res[8][1]) and all(
                LR.beq(a, b) for a, b in zip(res[0][1], res[8][1]))
            launches_ok = res[0][2] == 1 and res[8][2] == 0
            ok &= same and launches_ok
            rows.append({"M": M, "same_ids_x_lids_wts": same, "triton_route_launches_off_on": [res[0][2], res[8][2]]})
        c = cases[0]
        M = c["pooled"].shape[0]
        st = {"router_fp32_ext": ext, "bias": c["bias"], "g_preexp": c["gpre"]}
        dt = {"local_start": c["ls"]}
        mod.NP_RT_MAX_T = 8
        z9 = (torch.zeros((9, 4096), dtype=torch.bfloat16, device="cuda"), torch.zeros((9, 256), device="cuda"))
        o9 = lambda T: (torch.empty((T, 8), dtype=torch.int32, device="cuda"), torch.empty((T, 8), device="cuda"),  # noqa: E731
                        torch.empty((T, 8), dtype=torch.int32, device="cuda"),
                        torch.empty((T, 4096), dtype=torch.bfloat16, device="cuda"))
        neg = {
            "positive": _ok(mod, M, st, c["pooled"], c["logits"], dt),
            "T9": _ok(mod, 9, st, z9[0], z9[1], dt),
            "no_ext": _ok(mod, M, {**st, "router_fp32_ext": None}, c["pooled"], c["logits"], dt),
            "ext_without_fn": _ok(mod, M, {**st, "router_fp32_ext": object()}, c["pooled"], c["logits"], dt),
            "logits_bf16": _ok(mod, M, st, c["pooled"], c["logits"].to(torch.bfloat16), dt),
            "pooled_f32": _ok(mod, M, st, c["pooled"].float(), c["logits"], dt),
            "bias_bf16": _ok(mod, M, {**st, "bias": c["bias"].to(torch.bfloat16)}, c["pooled"], c["logits"], dt),
            "gpre_f32": _ok(mod, M, {**st, "g_preexp": c["gpre"].float()}, c["pooled"], c["logits"], dt),
            "ls_int64": _ok(mod, M, st, c["pooled"], c["logits"], {"local_start": c["ls"].long()}),
            "logits_strided": _ok(mod, M, st, c["pooled"], torch.zeros((M, 512), device="cuda")[:, ::2], dt),
        }
        import inspect
        scope = {}
        if len(inspect.signature(mod._np_rt_ok).parameters) == 9:   # V4b: alignment of every vector operand, outputs
            ob = o9(M)
            neg.update({
                "bias_offset_view_4mod16": _ok(mod, M, {**st, "bias": _offset(c["bias"])}, c["pooled"], c["logits"], dt),
                "gpre_offset_view_2mod16": _ok(mod, M, {**st, "g_preexp": _offset(c["gpre"])}, c["pooled"], c["logits"], dt),
                "logits_offset_view": _ok(mod, M, st, c["pooled"], _offset(c["logits"]), dt),
                "pooled_offset_view": _ok(mod, M, st, _offset(c["pooled"]), c["logits"], dt),
                "x_offset_view": _ok(mod, M, st, c["pooled"], c["logits"], dt, (*ob[:3], _offset(ob[3]))),
                "ids_int64": _ok(mod, M, st, c["pooled"], c["logits"], dt, (ob[0].long(), *ob[1:])),
                "wts_shape": _ok(mod, M, st, c["pooled"], c["logits"], dt, (ob[0], torch.empty((M, 9), device="cuda"), *ob[2:])),
                "lids_strided": _ok(mod, M, st, c["pooled"], c["logits"], dt,
                                    (ob[0], ob[1], torch.empty((M, 16), dtype=torch.int32, device="cuda")[:, ::2], ob[3])),
                "x_f32": _ok(mod, M, st, c["pooled"], c["logits"], dt, (*ob[:3], ob[3].float())),
            })
            ptrs = {"bias_offset": _offset(c["bias"]).data_ptr() % 16, "gpre_offset": _offset(c["gpre"]).data_ptr() % 16}
            accepted = []
            for T in range(1, 34):
                pz = torch.zeros((T, 4096), dtype=torch.bfloat16, device="cuda")
                lz = torch.zeros((T, 256), device="cuda")
                if _ok(mod, T, st, pz, lz, dt, o9(T)):
                    accepted.append(T)
            scope = {"accepted_T_1_to_33": accepted, "offset_ptr_mod16": ptrs}
        mod.NP_RT_MAX_T = 0
        neg["max_t_0"] = _ok(mod, M, st, c["pooled"], c["logits"], dt)
        neg_ok = neg["positive"] and not any(v for k, v in neg.items() if k != "positive")
        if scope:
            neg_ok &= scope["accepted_T_1_to_33"] == list(range(1, 9))
            neg["scope"] = scope
        ok &= neg_ok
    finally:
        for k, v in saved.items():
            setattr(mod, k, v)
    return ok, rows, neg


def main():
    t0 = time.time()
    mod = load(FILE, "keell_v4_local")
    rep = {"file": os.path.basename(FILE), "md5": hashlib.md5(open(FILE, "rb").read()).hexdigest(),
           "gpu": torch.cuda.get_device_name(0), "evidence": "MEASURED local sm_120 (not H200)"}
    rep["K0"] = k0()
    ok = rep["K0"]["helpers_verbatim"] and rep["K0"]["kernel_text_in_file"]
    print("K0", rep["K0"]["helpers_verbatim"], rep["K0"]["kernel_text_in_file"], len(rep["K0"]["route_norm_diff_lines"]), flush=True)
    exts = {tree: build_router(mod, tree) for tree in (120, 90)}
    emu = LR.emu_ext()
    agg = {"cases": 0, "I1_fail": 0, "I2_route_fail": 0, "I2_x90_fail": 0, "E0_fail": 0, "x90_vs_triton120_elems": 0}
    per_m = {}
    for M in range(1, 9):
        cases_m, eager120, eager90 = [], [], []
        for kind in LR.KINDS:
            for s in range(3):
                seed = 7000 + 1000 * M + 37 * LR.KINDS.index(kind) + s
                c = LR.make_case(M, kind, seed)
                tri = LR.triton_route(mod, c)          # ids, wts, lids, xm
                r120 = np_route(exts[120], c)          # ids, wts, lids, xm
                r90 = np_route(exts[90], c)
                x90 = torch.empty_like(c["pooled"]); x120 = torch.empty_like(c["pooled"])
                emu.emu90(c["pooled"], c["gpre"], x90)
                emu.emu120(c["pooled"], c["gpre"], x120)
                torch.cuda.synchronize()
                i1 = all(LR.beq(a, b) for a, b in zip(r120, tri))
                i2r = all(LR.beq(a, b) for a, b in zip(r90[:3], tri[:3]))
                i2x = LR.beq(r90[3], x90)
                e0 = LR.beq(x120, tri[3])
                agg["cases"] += 1
                agg["I1_fail"] += int(not i1)
                agg["I2_route_fail"] += int(not i2r)
                agg["I2_x90_fail"] += int(not i2x)
                agg["E0_fail"] += int(not e0)
                agg["x90_vs_triton120_elems"] += LR.nbad(r90[3], tri[3])
                if not (i1 and i2r and i2x and e0):
                    print("FAIL", M, kind, s, i1, i2r, i2x, e0, flush=True)
                cases_m.append(c)
                eager120.append(r120)
                eager90.append(r90)
        g = graph_replay(exts[90], cases_m, eager90)
        p = pdl_replay(exts[90], cases_m, eager90)
        per_m[M] = {"graph_replays": g, "pdl_replays": p}
        print(f"M={M}: cases {len(cases_m)}, graph {g}, pdl {p}", flush=True)
        ok &= g[1] == 0 and p[1] == 0
    ok &= agg["I1_fail"] == 0 and agg["I2_route_fail"] == 0 and agg["I2_x90_fail"] == 0 and agg["E0_fail"] == 0
    rep["identity"] = agg
    rep["replays_tree90"] = per_m
    gl_cases = [LR.make_case(M, "normal", 99 + M) for M in (1, 2, 3, 5, 8)]
    gok, grows, neg = glue_test(mod, exts[120], gl_cases)
    rep["D1_glue"] = {"ok": gok, "rows": grows, "np_rt_ok": neg}
    ok &= gok
    rep["seconds"] = round(time.time() - t0, 1)
    rep["verdict"] = "PASS" if ok else "FAIL"
    with open(os.path.join(HERE, f"local_{STEM}_route_test.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps({"identity": agg, "D1": gok, "neg": neg}, indent=1))
    print(rep["verdict"])


if __name__ == "__main__":
    main()
