#!/usr/bin/env python3
"""Local (RTX 5070 Ti, sm_120) test of p3_sow3's SOW route mode (L2). NOT an H200 test, never a timing.

Everything runs the generated decode file's OWN code (keell/cand_keell_p3_sow3.py imported as a module): its Triton
_graft_route (the kernel route mode replaces), its _sow_ext / _SowRun / _sow_scratch / _ma_prepare, and its patched
_graft_after_attention. SOW is built with a 1-slot ring (sm_120: 99 KB of shared memory per block; H200 file: 3).

  I1  route mode with OKS_RT_TREE=120 (Triton's sm_120 sum-of-squares order) vs the real Triton _graft_route on this
      GPU: ids (SOW's ids output), routing weights, local ids and the normalized x (CTA 0's debug copies), bitwise.
  I2  route mode as built for the H200 (OKS_RT_TREE=90): ids / weights / local ids vs Triton bitwise (no tree in
      them); x vs an emulator generated mechanically from the PTX DAG of Triton's sm_90 build (route/
      graft_route_sm90jit.ptx, the JIT build with the decode call's specialization), bitwise. The same generator fed
      with this GPU's Triton PTX must reproduce the real Triton x bitwise (E0: validates the generator).
  I3  the MoE output of route mode equals plain SOW (okc_run) fed with the reference routing (Triton's ids / weights,
      and Triton's x for the 120 build, the sm_90-emulated x for the 90 build), bitwise.
  G1  exhaustive: bf16(1 + g) by FP32 add + RN (route mode) == the BF16 add Triton's SASS uses (HADD2.BF16), 2^16 g.
  R1  queued CUDA-graph replays with changing inputs, R2 PDL early-launch replays (producer writes the router outputs
      late): outputs and ids bit-identical to eager.
  D1  the decode glue: _graft_after_attention (stubs around the patched branch) with SOW_RT on vs off: same MoE output
      and ids bitwise, no _graft_route launch in route mode; _sow_rt_ok negative cases.
Cases: M = 1..3; normal, ties (quantized logits / bias), all-equal, bias-only ties, extreme magnitudes (sigmoid
saturation, zero / huge / subnormal pooled rows), empty-local and all-local routes, local_start 0..224 and odd values.

  OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_MEM=8G dev/gpurun .venv-judge/bin/python \
      problems/moe_w4a16/smallt_onelayout_20261102/local_route_test.py
"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "route"))
import local_sow_test as T  # noqa: E402  (CUDA_HOME / PATH / TORCH_EXTENSIONS_DIR for the slot-held nvcc)
import local_decode_sow_test as LD  # noqa: E402
import ptx_dag  # noqa: E402

torch = T.torch
from torch.utils.cpp_extension import load_inline  # noqa: E402

FILE = os.path.join(LD.DEC, "keell", "cand_keell_p3_sow3.py")
SC6 = ("-DOKC_PRMTSC=1", "-DOKC_SC6W=1")


# ------------------------------------------------------------------------------------------- emulator from PTX DAGs
def dag_c(root):
    """SSA C statements for a parsed per-lane DAG (ptx_dag tuples); returns (lines, result name)."""
    lines, memo = [], {}

    def emit(e):
        if e[0] == "x":
            return f"x[{e[1]}]"
        if e in memo:
            return memo[e]
        a = [emit(t) for t in e[1:]]
        v = f"v{len(lines)}"
        if e[0] == "add":
            lines.append(f"  const float {v} = __fadd_rn({a[0]}, {a[1]});")
        elif e[0] == "mul":
            lines.append(f"  const float {v} = __fmul_rn({a[0]}, {a[1]});")
        elif e[0] == "fma":
            lines.append(f"  const float {v} = __fmaf_rn({a[0]}, {a[1]}, {a[2]});")
        else:
            raise ValueError(e[0])
        memo[e] = v
        return v

    return lines, emit(root)


def emu_ext():
    """emu90 / emu120: Triton's kind-0 program of the sm_90 JIT build / this GPU's build, from their PTX."""
    srcs = []
    for tag, ptx in (("90", "graft_route_sm90jit.ptx"), ("120", "graft_route_sm120.ptx")):
        r = ptx_dag.parse(os.path.join(HERE, "route", ptx))
        assert r["k0_shfl"][:5] == [16, 8, 4, 2, 1]
        assert [o for o, _ in r["k0_loads"]] == [512 * i for i in range(16)]
        lines, res = dag_c(r["k0_root"])
        bfly = "".join(f"  s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, {o}));\n" for o in r["k0_shfl"][:5])
        srcs.append(f"""
__global__ void emu{tag}_k(const __nv_bfloat16* pooled, const __nv_bfloat16* gpre, __nv_bfloat16* xo) {{
  const int t = blockIdx.x, l = threadIdx.x;
  float x[128];
#pragma unroll
  for (int n = 0; n < 128; ++n) x[n] = __bfloat162float(pooled[t * 4096 + 256 * (n >> 3) + 8 * l + (n & 7)]);
{chr(10).join(lines)}
  float s = {res};
{bfly}  // Triton's SASS (both archs): FFMA(S, 2^-12, 1e-5) for div.full(S, 4096) + 1e-5, then MUFU.RSQ
  const float m2 = __fmaf_rn(s, __uint_as_float(0x39800000u), __uint_as_float(0x3727C5ACu));
  float rs;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs) : "f"(m2));
  for (int n = 0; n < 128; ++n) {{
    const int e = 256 * (n >> 3) + 8 * l + (n & 7);
    const float gp = __bfloat162float(__float2bfloat16_rn(__fadd_rn(1.f, __bfloat162float(gpre[e]))));
    xo[t * 4096 + e] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(rs, x[n]), gp));
  }}
}}
void emu{tag}(torch::Tensor pooled, torch::Tensor gpre, torch::Tensor xo) {{
  emu{tag}_k<<<(unsigned)pooled.size(0), 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)pooled.data_ptr(), (const __nv_bfloat16*)gpre.data_ptr(), (__nv_bfloat16*)xo.data_ptr());
}}
""")
    gp = r"""
__global__ void gp_k(unsigned long long* bad) {
  const unsigned u = blockIdx.x * blockDim.x + threadIdx.x;   // every BF16 pattern
  const __nv_bfloat16 g = __ushort_as_bfloat16((unsigned short)u);
  const __nv_bfloat16 a = __hadd(g, __float2bfloat16(1.f));                            // BF16 add, one rounding
  const __nv_bfloat16 b = __float2bfloat16_rn(__fadd_rn(1.f, __bfloat162float(g)));   // route mode
  const unsigned short ua = __bfloat16_as_ushort(a), ub = __bfloat16_as_ushort(b);
  const bool nan = __hisnan(g);
  if (!nan && ua != ub) atomicAdd(bad, 1ull);
  if (nan) atomicAdd(bad + 1, 1ull);
}
std::vector<int64_t> gp_check() {
  auto bad = torch::zeros({2}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  gp_k<<<256, 256, 0, at::cuda::getCurrentCUDAStream()>>>((unsigned long long*)bad.data_ptr());
  auto h = bad.cpu();
  return {h[0].item<int64_t>(), h[1].item<int64_t>()};
}
"""
    cu = "#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_bf16.h>\n" + "".join(srcs) + gp
    cpp = ("void emu90(torch::Tensor pooled, torch::Tensor gpre, torch::Tensor xo);\n"
           "void emu120(torch::Tensor pooled, torch::Tensor gpre, torch::Tensor xo);\n"
           "std::vector<int64_t> gp_check();\n")
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    tag = hashlib.sha1(cu.encode()).hexdigest()[:10]
    return load_inline(name=f"rt_emu_{tag}_sm{arch}", cpp_sources=cpp, cuda_sources=cu,
                       functions=["emu90", "emu120", "gp_check"],
                       extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)


# ------------------------------------------------------------------------------------------------------ test inputs
def make_case(M, kind, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    pooled = torch.randn(M, 4096, generator=g, device=dev) * 0.5
    logits = torch.randn(M, 256, generator=g, device=dev) * 2.0
    bias = torch.randn(256, generator=g, device=dev) * 0.05
    gpre = torch.randn(4096, generator=g, device=dev) * 0.1
    ls = 32 * int(torch.randint(0, 8, (1,), generator=g, device=dev).item())
    if kind == "ties":            # few distinct logits / bias values: many equal sel values, ties across the top-8 edge
        logits = torch.round(logits * 2) / 2
        bias = torch.round(bias * 20) / 20
    elif kind == "allsame":       # every sel equal: the picks are experts 0..7
        logits = torch.full_like(logits, 0.25)
        bias = torch.zeros_like(bias)
    elif kind == "biasties":      # equal logits per token, bias with duplicates: bias decides, then the index
        logits = logits[:, :1].expand(M, 256).contiguous()
        bias = torch.randint(0, 4, (256,), generator=g, device=dev).float() / 100
    elif kind == "zeros":         # +0 / -0 sel and logits: they compare equal
        logits = torch.where(torch.rand(M, 256, generator=g, device=dev) < 0.5, torch.zeros_like(logits), -torch.zeros_like(logits))
        bias = -torch.sigmoid(torch.zeros(256, device=dev))   # sel = 0.5 - 0.5 = +0 for every expert
    elif kind == "extreme":       # sigmoid saturation (ex2 overflow / underflow), huge / zero / subnormal pooled rows
        sel = torch.rand(M, 256, generator=g, device=dev)
        logits = torch.where(sel < 0.2, logits * 1e4, logits)
        logits = torch.where(sel > 0.9, torch.sign(logits) * 3e38, logits)
        pooled[0, :] = pooled[0, :] * 1e30 if M > 1 else pooled[0, :]
        if M > 1:
            pooled[1, :] = 0.0
        if M > 2:
            pooled[2, :] = pooled[2, :] * 1e-39
        gpre[:64] = -1.0          # gain bf16(1 + w) = 0
        gpre[64:128] = 3e3
    elif kind == "empty":         # every pick outside [ls, ls + 32)
        logits[:, :32] += 20.0
        ls = 128
    elif kind == "alllocal":      # every pick local
        ls = 32 * int(torch.randint(0, 8, (1,), generator=g, device=dev).item())
        logits[:, ls:ls + 32] += 20.0
    elif kind == "lsodd":         # local_start not a multiple of 32 (generic modulo)
        ls = [5, 250, 255][seed % 3]
    pooled = pooled.to(torch.bfloat16).contiguous()
    gpre = gpre.to(torch.bfloat16).contiguous()
    return {"pooled": pooled, "logits": logits.float().contiguous(), "bias": bias.float().contiguous(), "gpre": gpre,
            "ls": torch.tensor([ls], dtype=torch.int32, device=dev)}


KINDS = ("normal", "ties", "allsame", "biasties", "zeros", "extreme", "empty", "alllocal", "lsodd")


def triton_route(mod, c):
    M = c["pooled"].shape[0]
    ids = torch.full((M, 8), -7, dtype=torch.int32, device="cuda")
    lids = torch.full((M, 8), -7, dtype=torch.int32, device="cuda")
    wts = torch.full((M, 8), float("nan"), device="cuda")
    xm = torch.empty((M, 4096), dtype=torch.bfloat16, device="cuda")
    mod._graft_route[(M, 2)](c["pooled"], c["logits"], c["logits"], c["bias"], c["gpre"], ids, wts, xm, c["ls"], lids,
                             SPLIT=True, EARLY=mod._GRAFT_ROUTE_EARLY, PACKED=0, num_warps=1, launch_pdl=True)
    return ids, wts, lids, xm


def run_route(sow, w, nsm, c, dbg=True):
    M = c["pooled"].shape[0]
    ids = torch.full((M, 8), -7, dtype=torch.int32, device="cuda")
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device="cuda")
    d = [torch.full((M, 8), float("nan"), device="cuda"), torch.full((M, 8), -9, dtype=torch.int32, device="cuda"),
         torch.full((M, 4096), float("nan"), device="cuda").to(torch.bfloat16)] if dbg else []
    sow.okc_run_route(w, c["pooled"], c["logits"], c["bias"], c["gpre"], c["ls"], ids, out, 0, 32, nsm, d)
    return ids, out, d


def bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def beq(a, b):
    return bool(torch.equal(bits(a), bits(b)))


def nbad(a, b):
    return int((bits(a) != bits(b)).sum())


# --------------------------------------------------------------------------------------------------- replay tests
def graph_replay(sow, w, nsm, cases, eager):
    st = {k: cases[0][k].clone() for k in ("pooled", "logits", "bias", "gpre", "ls")}
    M = st["pooled"].shape[0]
    sids = torch.empty((M, 8), dtype=torch.int32, device="cuda")
    sout = torch.empty((M, 4096), dtype=torch.bfloat16, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            sow.okc_run_route(w, st["pooled"], st["logits"], st["bias"], st["gpre"], st["ls"], sids, sout, 0, 32, nsm)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        sow.okc_run_route(w, st["pooled"], st["logits"], st["bias"], st["gpre"], st["ls"], sids, sout, 0, 32, nsm)
    torch.cuda.synchronize()
    reps = 8 * len(cases)
    outs = []
    for r in range(reps):
        c = cases[r % len(cases)]
        for k in st:
            st[k].copy_(c[k], non_blocking=True)
        gr.replay()
        outs.append((sids.clone(), sout.clone()))
    torch.cuda.synchronize()
    bad = sum(int(not (torch.equal(i, eager[r % len(cases)][0]) and beq(o, eager[r % len(cases)][1])))
              for r, (i, o) in enumerate(outs))
    return reps, bad


def pdl_replay(sow, w, nsm, cases, eager):
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    prod = load_inline(name=f"sowpdl_{hashlib.sha1(T.PDL_SRC.encode()).hexdigest()[:8]}_sm{arch}",
                       cpp_sources="void pdl_copy(torch::Tensor src, torch::Tensor dst, int64_t spin);",
                       cuda_sources=T.PDL_SRC, functions=["pdl_copy"],
                       extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
    src = {k: cases[0][k].clone() for k in ("pooled", "logits")}
    dst = {k: torch.zeros_like(v) for k, v in src.items()}
    fix = {k: cases[0][k].clone() for k in ("bias", "gpre", "ls")}
    M = src["pooled"].shape[0]
    sids = torch.empty((M, 8), dtype=torch.int32, device="cuda")
    sout = torch.empty((M, 4096), dtype=torch.bfloat16, device="cuda")
    spin = 40000

    def step():
        prod.pdl_copy(src["logits"], dst["logits"], spin)
        prod.pdl_copy(src["pooled"], dst["pooled"], spin)
        sow.okc_run_route(w, dst["pooled"], dst["logits"], fix["bias"], fix["gpre"], fix["ls"], sids, sout, 0, 32, nsm)

    def load(c):
        src["pooled"].copy_(c["pooled"]); src["logits"].copy_(c["logits"])
        fix["bias"].copy_(c["bias"]); fix["gpre"].copy_(c["gpre"]); fix["ls"].copy_(c["ls"])

    sow.okc_set_pdl(1)
    try:
        load(cases[0])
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
        outs = []
        reps = 4 * len(cases)
        for r in range(reps):
            load(cases[r % len(cases)])
            gr.replay()
            outs.append((sids.clone(), sout.clone()))
        torch.cuda.synchronize()
    finally:
        sow.okc_set_pdl(0)
    bad = sum(int(not (torch.equal(i, eager[r % len(cases)][0]) and beq(o, eager[r % len(cases)][1])))
              for r, (i, o) in enumerate(outs))
    return reps, bad


# ------------------------------------------------------------------------------------------------------ glue test
class _NoLaunch:
    """stands in for a Triton launcher K[grid](...): no-op"""

    def __getitem__(self, grid):
        return lambda *a, **k: None


class _Count:
    """wraps a Triton launcher and counts launches"""

    def __init__(self, k):
        self.k, self.n = k, 0

    def __getitem__(self, grid):
        f = self.k[grid]

        def run(*a, **kw):
            self.n += 1
            return f(*a, **kw)
        return run


def glue_test(mod, sow, w, nsm, cases):
    names = ("dense", "_graft_boundary", "_boundary1", "_boundary2", "_pool_router_fp32", "_np_gather_unpool",
             "_graft_route", "SOW_RT")
    saved = {k: getattr(mod, k) for k in names}
    cap = {}
    rows, ok = [], True
    try:
        mod.dense = lambda x, wt, T_, state=None, name=None: (torch.zeros(1, device="cuda"), 1)
        mod._graft_boundary = lambda *a, **k: True
        mod._boundary1 = _NoLaunch()
        mod._boundary2 = _NoLaunch()
        mod._pool_router_fp32 = lambda h, hr, T_, state, ppick: ((cap["pooled"], cap["logits"]), -1)

        def gather(m, wu, T_, state):
            cap["m"] = m.clone()
            return torch.zeros((1, T_, 8192), dtype=torch.bfloat16, device="cuda")
        mod._np_gather_unpool = gather
        cnt = _Count(saved["_graft_route"])
        mod._graft_route = cnt
        for c in cases:
            M = c["pooled"].shape[0]
            cap["pooled"], cap["logits"] = c["pooled"], c["logits"]
            state = {"moe_pick": {}, "bank": None, "ma_ok": True, "sow": sow, "ma_w": w, "ma_scratch": None, "nsm": nsm,
                     "bias": c["bias"], "g_preexp": c["gpre"], "o": None, "graft": {}, "mm_pick": {},
                     "unpool_slice": torch.zeros(1, device="cuda"), "unpool": torch.zeros(1, device="cuda"),
                     "gate1": None, "gate2": None, "g_preffn": None, "g_postffn": None, "g_next": None}
            data = {"stream": torch.zeros((M, 8192), dtype=torch.bfloat16, device="cuda"), "local_start": c["ls"]}
            o_in = torch.zeros((M, 4096), dtype=torch.bfloat16, device="cuda")
            res = {}
            for rt in (False, True):
                mod.SOW_RT = rt
                n0 = cnt.n
                _, _, ids = mod._graft_after_attention(data, state, o_in, None, M)
                torch.cuda.synchronize()
                res[rt] = (ids.clone(), cap["m"].clone(), cnt.n - n0)
            same = torch.equal(res[False][0], res[True][0]) and beq(res[False][1], res[True][1])
            launches_ok = res[False][2] == 1 and res[True][2] == 0
            ok &= same and launches_ok
            rows.append({"M": M, "same_ids_and_moe_out": same, "route_launches_off_on": [res[False][2], res[True][2]]})
        # _sow_rt_ok: negative cases (metadata only)
        c = cases[0]
        M = c["pooled"].shape[0]
        st = {"sow": sow, "bias": c["bias"], "g_preexp": c["gpre"]}
        dt = {"local_start": c["ls"]}
        mod.SOW_RT = True
        neg = {
            "positive": mod._sow_rt_ok(M, st, c["pooled"], c["logits"], dt, True),
            "T4": mod._sow_rt_ok(4, st, torch.zeros((4, 4096), dtype=torch.bfloat16, device="cuda"),
                                  torch.zeros((4, 256), device="cuda"), dt, True),
            "no_sow": mod._sow_rt_ok(M, {**st, "sow": None}, c["pooled"], c["logits"], dt, True),
            "marlin": mod._sow_rt_ok(M, st, c["pooled"], c["logits"], dt, False),
            "logits_bf16": mod._sow_rt_ok(M, st, c["pooled"], c["logits"].to(torch.bfloat16), dt, True),
            "pooled_f32": mod._sow_rt_ok(M, st, c["pooled"].float(), c["logits"], dt, True),
            "bias_bf16": mod._sow_rt_ok(M, {**st, "bias": c["bias"].to(torch.bfloat16)}, c["pooled"], c["logits"], dt, True),
            "ls_int64": mod._sow_rt_ok(M, st, c["pooled"], c["logits"], {"local_start": c["ls"].long()}, True),
            "logits_strided": mod._sow_rt_ok(M, st, c["pooled"], torch.zeros((M, 512), device="cuda")[:, ::2], dt, True),
        }
        neg_ok = neg["positive"] and not any(v for k, v in neg.items() if k != "positive")
        ok &= neg_ok
    finally:
        for k, v in saved.items():
            setattr(mod, k, v)
    return ok, rows, neg


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "local", "local_route_test.json"))
    args = ap.parse_args()
    t0 = time.time()
    src_md5 = hashlib.md5(open(FILE, "rb").read()).hexdigest()
    mod = LD.load(FILE, "p3_sow3_under_test")
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    report = {"gpu": torch.cuda.get_device_name(0), "evidence": "MEASURED local sm_120 (not H200)", "file_md5": src_md5}
    emu = emu_ext()
    gbad, gnan = emu.gp_check()
    report["G1_gain_bf16_add_vs_fp32_add_rn"] = {"patterns": 65536, "mismatch_non_nan": gbad, "nan_inputs_skipped": gnan}
    ok = gbad == 0
    print(f"G1 bf16(1+g): mismatches {gbad} over 65536 patterns ({gnan} NaN skipped)", flush=True)

    wd = LD.decode_weights(31)
    st = {"ma_ok": True, "ma_sc6": True, "ma_sfx": SC6}
    mod._ma_prepare(wd, st)
    w = st["ma_w"]
    mod.SOW_NS = 1   # sm_120: 99 KB of shared memory per block (H200 file default 3)
    sows = {tree: mod._SowRun(mod._sow_ext(SC6 + (() if tree == 90 else ("-DOKS_RT_TREE=120",))), mod._sow_scratch("cuda"))
            for tree in (120, 90)}
    report["attrs"] = {str(k): {"plain": list(v._ext.okc_attrs()), "route": list(v._ext.okc_attrs_rt())} for k, v in sows.items()}
    rows = []
    agg = {"I1": 0, "I2": 0, "I3": 0, "E0": 0, "x90_vs_triton120_mismatch_elems": 0, "cases": 0}
    per_m = {}
    for M in (1, 2, 3):
        for kind in KINDS:
            for s in range(args.seeds):
                seed = 1000 * M + 37 * KINDS.index(kind) + s
                c = make_case(M, kind, seed)
                ids_t, wts_t, lids_t, xm_t = triton_route(mod, c)
                x90 = torch.empty_like(xm_t)
                x120 = torch.empty_like(xm_t)
                emu.emu90(c["pooled"], c["gpre"], x90)
                emu.emu120(c["pooled"], c["gpre"], x120)
                r = {}
                for tree, sow in sows.items():
                    r[tree] = run_route(sow, w, nsm, c)
                torch.cuda.synchronize()
                e0 = beq(x120, xm_t)
                i1 = (torch.equal(r[120][0], ids_t) and beq(r[120][2][0], wts_t) and torch.equal(r[120][2][1], lids_t)
                      and beq(r[120][2][2], xm_t))
                i2 = (torch.equal(r[90][0], ids_t) and beq(r[90][2][0], wts_t) and torch.equal(r[90][2][1], lids_t)
                      and beq(r[90][2][2], x90))
                # I3: plain SOW with the reference routing
                outp = {}
                for tree, sow in sows.items():
                    o = torch.empty_like(xm_t)
                    sow.okc_set_pdl(0)
                    sow.okc_run(w, None, xm_t if tree == 120 else x90, lids_t, wts_t, o, 0, 32, nsm)
                    outp[tree] = o
                torch.cuda.synchronize()
                i3 = beq(r[120][1], outp[120]) and beq(r[90][1], outp[90])
                nloc = int((lids_t >= 0).sum())
                zero_ok = nloc > 0 or bool((r[90][1] == 0).all())
                row = {"M": M, "kind": kind, "seed": seed, "ls": int(c["ls"].item()), "local_routes": nloc,
                       "E0": e0, "I1": i1, "I2": i2, "I3": i3, "empty_local_zero_out": zero_ok,
                       "x90_vs_triton120_mismatch_elems": nbad(r[90][2][2], xm_t)}
                if not i1:
                    row["I1_detail"] = {"ids": nbad(r[120][0], ids_t), "w": nbad(r[120][2][0], wts_t),
                                        "lids": nbad(r[120][2][1], lids_t), "x": nbad(r[120][2][2], xm_t)}
                if not i2:
                    row["I2_detail"] = {"ids": nbad(r[90][0], ids_t), "w": nbad(r[90][2][0], wts_t),
                                        "lids": nbad(r[90][2][1], lids_t), "x_vs_emu90": nbad(r[90][2][2], x90)}
                rows.append(row)
                agg["cases"] += 1
                for k in ("I1", "I2", "I3", "E0"):
                    agg[k] += int(not row[k])
                agg["x90_vs_triton120_mismatch_elems"] += row["x90_vs_triton120_mismatch_elems"]
                ok &= e0 and i1 and i2 and i3 and zero_ok
                if not (e0 and i1 and i2 and i3 and zero_ok):
                    print("FAIL", json.dumps(row), flush=True)
                per_m.setdefault(M, []).append((c, (r[90][0].clone(), r[90][1].clone())))
    report["identity"] = {"fail_counts": agg, "rows": rows}
    print(f"identity: cases {agg['cases']}  I1 fail {agg['I1']}  I2 fail {agg['I2']}  I3 fail {agg['I3']}  E0 fail {agg['E0']}  "
          f"(x of the H200 build vs this GPU's Triton x: {agg['x90_vs_triton120_mismatch_elems']} differing elements, "
          f"expected: different sum orders)", flush=True)
    rep = {}
    for M, items in per_m.items():
        cases = [c for c, _ in items]
        eager = [e for _, e in items]
        n1, b1 = graph_replay(sows[90], w, nsm, cases, eager)
        n2, b2 = pdl_replay(sows[90], w, nsm, cases, eager)
        rep[M] = {"replays": n1, "mismatch": b1, "pdl_replays": n2, "pdl_mismatch": b2}
        ok &= b1 == 0 and b2 == 0
    report["replay_tree90"] = rep
    print("replays:", json.dumps(rep), flush=True)
    gcases = [make_case(M, kind, 9000 + 10 * M + i) for M in (1, 2, 3) for i, kind in enumerate(("normal", "ties", "empty", "lsodd"))]
    gok, grows, neg = glue_test(mod, sows[120], w, nsm, gcases)
    report["glue"] = {"ok": gok, "rows": grows, "sow_rt_ok_cases": neg}
    ok &= gok
    print(f"glue: ok={gok} cases={len(grows)} sow_rt_ok={neg}", flush=True)
    report["ok"] = bool(ok)
    report["wall_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print("ALL OK" if ok else "FAILURES", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
