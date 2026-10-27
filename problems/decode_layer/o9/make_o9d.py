"""Round o9d LAB: cuBLASLt algorithm choice for the T128/T256 projections (prepare-time lab + in-layer A/B).

The O9-2 profile: at T128 the four projections take ~73 us per layer on cuBLAS (two split-K GEMMs + 2 splitKreduce
kernels), at T256 ~91 us (~54% of BF16 peak); the DRAM / FLOP floors are ~40-55 / ~60 us. F.linear takes cuBLAS's
default heuristic. This lab asks cuBLASLt itself for its top algorithms (heuristic list, workspace <= 32 MB, FP32
compute, no reduced-precision reduction) for the exact (M, N, K) of each projection at M = 128 / 256, times every
algorithm standalone (graph replay, cold L2) next to F.linear / torch.mm on the transposed copy, checks each against
F.linear, and then A/Bs in-layer (sliding + full): base | "lt" = the best standalone algorithm per projection.
New plan choice ("lt", (M, N, K, algo index), fallback choice); used only when x has exactly M rows, else the fallback.
usage: python make_o9d.py <cand_o9b_frozen.py> <out.py> [lab | frozen "<{bucket: {proj: attrs}}>"]
frozen: LT_FROZEN = {bucket: {projection: cuBLASLt config attributes (id, tile, splitK, reduction, swizzle, custom,
stages, inner, cluster)}}; prepare rebuilds each algorithm (cublasLtMatmulAlgoInit + config + AlgoCheck), checks it
against F.linear on random rows (rel < 1e-2, finite) and only then routes that projection at exactly M = bucket rows
through it; anything that fails keeps the plan's own choice."""
import sys

base, outp = sys.argv[1:3]
mode = sys.argv[3] if len(sys.argv) > 3 else "lab"
assert mode in ("lab", "frozen")
src = open(base).read()


def rep(old, new, n=1):
    global src
    c = src.count(old)
    assert c == n, (c, old[:120])
    src = src.replace(old, new)


LT = r'''

# ============================================================================ round o9d: cuBLASLt with an explicit algorithm
_LT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <cstring>
#include <dlfcn.h>
// cuBLASLt entry points resolved at run time from the library torch already loaded (no link-time -lcublasLt: the
// judge image ships only the versioned libcublasLt.so.N next to torch)
#define LT_FNS(X) X(Matmul) X(MatmulAlgoCheck) X(MatmulAlgoConfigGetAttribute) X(MatmulAlgoConfigSetAttribute) X(MatmulAlgoGetHeuristic) X(MatmulAlgoInit) X(MatmulDescCreate) X(MatmulDescSetAttribute) X(MatmulPreferenceCreate) X(MatmulPreferenceDestroy) X(MatmulPreferenceSetAttribute) X(MatrixLayoutCreate)
struct LtApi {
#define LT_DECL_FN(f) decltype(&cublasLt##f) f = nullptr;
  LT_FNS(LT_DECL_FN)
#undef LT_DECL_FN
};
static LtApi& lt_api() {
  static LtApi a;
  static bool init = false;
  if (!init) {
    const char* names[] = {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"};
    void* h = nullptr;
    for (const char* n : names)
      if ((h = dlopen(n, RTLD_NOW | RTLD_NOLOAD)) != nullptr) break;
    if (h == nullptr)
      for (const char* n : names)
        if ((h = dlopen(n, RTLD_NOW | RTLD_LOCAL)) != nullptr) break;
    TORCH_CHECK(h != nullptr, "cublasLt: library not found");
#define LT_LOAD_FN(f) a.f = (decltype(&cublasLt##f))dlsym(h, "cublasLt" #f); TORCH_CHECK(a.f != nullptr, "cublasLt: no symbol " #f);
    LT_FNS(LT_LOAD_FN)
#undef LT_LOAD_FN
    init = true;
  }
  return a;
}
#define LTF(f) (lt_api().f)

namespace {
struct LtDesc {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, c;
};
std::map<std::tuple<int64_t, int64_t, int64_t>, LtDesc> g_desc;

void ck(cublasStatus_t s, const char* w) { TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cublasLt ", w, ": ", (int)s); }

// y[M, N] (row-major) = x[M, K] (row-major) . W[N, K]^T (row-major): column-major C[N, M] = op_T(W) . x
LtDesc& desc(int64_t M, int64_t N, int64_t K) {
  auto key = std::make_tuple(M, N, K);
  auto it = g_desc.find(key);
  if (it != g_desc.end()) return it->second;
  LtDesc d;
  ck(LTF(MatmulDescCreate)(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  ck(LTF(MatmulDescSetAttribute)(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "transa");
  ck(LTF(MatmulDescSetAttribute)(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "transb");
  ck(LTF(MatrixLayoutCreate)(&d.a, CUDA_R_16BF, K, N, K), "layout a");
  ck(LTF(MatrixLayoutCreate)(&d.b, CUDA_R_16BF, K, M, K), "layout b");
  ck(LTF(MatrixLayoutCreate)(&d.c, CUDA_R_16BF, N, M, N), "layout c");
  return g_desc.emplace(key, d).first->second;
}
}  // namespace

// [n, 72] uint8: per algorithm the 64-byte cublasLtMatmulAlgo_t + its workspace size (uint64)
torch::Tensor lt_algos(int64_t M, int64_t N, int64_t K, int64_t nreq, int64_t ws_max) {
  cublasLtHandle_t h = at::cuda::getCurrentCUDABlasLtHandle();
  LtDesc& d = desc(M, N, K);
  cublasLtMatmulPreference_t pref;
  ck(LTF(MatmulPreferenceCreate)(&pref), "pref");
  uint64_t wsz = (uint64_t)ws_max;
  ck(LTF(MatmulPreferenceSetAttribute)(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)), "pref ws");
  std::vector<cublasLtMatmulHeuristicResult_t> res((size_t)nreq);
  int ret = 0;
  cublasStatus_t st = LTF(MatmulAlgoGetHeuristic)(h, d.op, d.a, d.b, d.c, d.c, pref, (int)nreq, res.data(), &ret);
  LTF(MatmulPreferenceDestroy)(pref);
  ck(st, "heuristic");
  auto out = torch::zeros({ret, 72}, torch::kUInt8);
  for (int i = 0; i < ret; ++i) {
    std::memcpy(out.data_ptr<uint8_t>() + i * 72, &res[i].algo, 64);
    uint64_t w = res[i].workspaceSize;
    std::memcpy(out.data_ptr<uint8_t>() + i * 72 + 64, &w, 8);
  }
  return out;
}

// config attributes of an algorithm blob: id, tile, splitK, reduction, cta swizzling, custom option, stages, inner
// shape, cluster shape (int64 each) -> a frozen file can rebuild exactly this algorithm with lt_algo_build
torch::Tensor lt_algo_attrs(torch::Tensor algo) {
  cublasLtMatmulAlgo_t a;
  std::memcpy(&a, algo.data_ptr<uint8_t>(), 64);
  auto out = torch::zeros({9}, torch::kInt64);
  int64_t* o = out.data_ptr<int64_t>();
  size_t wr = 0;
  int32_t i32 = 0; uint32_t u32 = 0; uint16_t u16 = 0;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_ID, &i32, sizeof(i32), &wr), "attr id"); o[0] = i32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &u32, sizeof(u32), &wr), "attr tile"); o[1] = u32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &i32, sizeof(i32), &wr), "attr splitk"); o[2] = i32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &u32, sizeof(u32), &wr), "attr red"); o[3] = u32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &u32, sizeof(u32), &wr), "attr swz"); o[4] = u32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &u32, sizeof(u32), &wr), "attr custom"); o[5] = u32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &u32, sizeof(u32), &wr), "attr stages"); o[6] = u32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &u16, sizeof(u16), &wr), "attr inner"); o[7] = u16;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &u16, sizeof(u16), &wr), "attr cluster"); o[8] = u16;
  return out;
}

// rebuild an algorithm from its config attributes for this (M, N, K); [72] blob, or empty if cuBLASLt rejects it
torch::Tensor lt_algo_build(int64_t M, int64_t N, int64_t K, torch::Tensor attrs) {
  const int64_t* v = attrs.data_ptr<int64_t>();
  LtDesc& d = desc(M, N, K);
  cublasLtHandle_t h = at::cuda::getCurrentCUDABlasLtHandle();
  cublasLtMatmulAlgo_t a;
  if (LTF(MatmulAlgoInit)(h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                             (int)v[0], &a) != CUBLAS_STATUS_SUCCESS)
    return torch::zeros({0}, torch::kUInt8);
  uint32_t u32; int32_t i32; uint16_t u16;
  bool ok = true;
  u32 = (uint32_t)v[1]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &u32, sizeof(u32)) == CUBLAS_STATUS_SUCCESS;
  i32 = (int32_t)v[2]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &i32, sizeof(i32)) == CUBLAS_STATUS_SUCCESS;
  u32 = (uint32_t)v[3]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &u32, sizeof(u32)) == CUBLAS_STATUS_SUCCESS;
  u32 = (uint32_t)v[4]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &u32, sizeof(u32)) == CUBLAS_STATUS_SUCCESS;
  u32 = (uint32_t)v[5]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &u32, sizeof(u32)) == CUBLAS_STATUS_SUCCESS;
  u32 = (uint32_t)v[6]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &u32, sizeof(u32)) == CUBLAS_STATUS_SUCCESS;
  u16 = (uint16_t)v[7]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &u16, sizeof(u16)) == CUBLAS_STATUS_SUCCESS;
  u16 = (uint16_t)v[8]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &u16, sizeof(u16)) == CUBLAS_STATUS_SUCCESS;
  if (!ok) return torch::zeros({0}, torch::kUInt8);
  cublasLtMatmulHeuristicResult_t r;
  if (LTF(MatmulAlgoCheck)(h, d.op, d.a, d.b, d.c, d.c, &a, &r) != CUBLAS_STATUS_SUCCESS || r.state != CUBLAS_STATUS_SUCCESS)
    return torch::zeros({0}, torch::kUInt8);
  auto out = torch::zeros({72}, torch::kUInt8);
  std::memcpy(out.data_ptr<uint8_t>(), &a, 64);
  uint64_t w = r.workspaceSize;
  std::memcpy(out.data_ptr<uint8_t>() + 64, &w, 8);
  return out;
}

void lt_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor algo, torch::Tensor ws) {
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(algo.numel() == 72 && algo.device().is_cpu(), "lt_gemm: algo blob");
  LtDesc& d = desc(M, N, K);
  cublasLtMatmulAlgo_t a;
  std::memcpy(&a, algo.data_ptr<uint8_t>(), 64);
  uint64_t need;
  std::memcpy(&need, algo.data_ptr<uint8_t>() + 64, 8);
  TORCH_CHECK((uint64_t)ws.numel() >= need, "lt_gemm: workspace");
  const float alpha = 1.f, beta = 0.f;
  ck(LTF(Matmul)(at::cuda::getCurrentCUDABlasLtHandle(), d.op, &alpha, w.data_ptr(), d.a, x.data_ptr(), d.b, &beta,
                    y.data_ptr(), d.c, y.data_ptr(), d.c, &a, ws.data_ptr(), (size_t)ws.numel(),
                    at::cuda::getCurrentCUDAStream()), "matmul");
}
"""
_LT_DECL = ("torch::Tensor lt_algos(int64_t M, int64_t N, int64_t K, int64_t nreq, int64_t ws_max);\n"
            "torch::Tensor lt_algo_attrs(torch::Tensor algo);\n"
            "torch::Tensor lt_algo_build(int64_t M, int64_t N, int64_t K, torch::Tensor attrs);\n"
            "void lt_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor algo, torch::Tensor ws);")
_LT = {"mod": None, "err": None}
LT_WS_BYTES = 32 * 2**20


def _lt_module():
    if _LT["mod"] is None and _LT["err"] is None:
        try:
            from torch.utils.cpp_extension import load_inline

            t0 = time.time()
            tag = _ms_hashlib.sha1(_LT_SRC.encode()).hexdigest()[:12]
            # host-only code: compiled by the C++ compiler (the judge's nvcc 13.0 front end crashed on <map> with
            # -std=c++20 in a .cu file: "internal error: assertion failed at lexical.c", O9-6)
            _LT["mod"] = load_inline(name=f"dl_lt_{tag}", cpp_sources=[_LT_SRC], with_cuda=True,
                                     functions=["lt_algos", "lt_algo_attrs", "lt_algo_build", "lt_gemm"], verbose=False)
            print(f"[lt] built in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            txt = str(e)
            errs = [ln for ln in txt.splitlines() if "error" in ln.lower()][:6]
            _LT["err"] = f"{type(e).__name__}: " + (" | ".join(errs) if errs else txt[-600:])
            print(f"[lt] build failed: {_LT['err'][:1500]}", flush=True)
    return _LT["mod"]


def _lt_gemm(x, w, choice, state):
    """("lt", (M, N, K, idx), fallback): cuBLASLt with algorithm idx of the prepare-time heuristic list for exactly
    this (M, N, K); None when this call cannot take it."""
    lt = state.get("lt")
    M, N, K, idx = choice[1]
    if lt is None or x.shape[0] != M or w.shape[0] != N or x.shape[1] != K or not x.is_contiguous():
        return None
    algos = lt["algos"].get((M, N, K))
    if algos is None or idx >= algos.shape[0]:
        return None
    y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    _LT["mod"].lt_gemm(x, w, y, algos[idx], lt["ws"])
    return y

'''

rep("# ============================================================================ plans\n",
    LT + "\n# ============================================================================ plans\n")
rep('''def _gemm(x, w, choice, state, pdl, pf=0, bnd=None, mom=None):
    if choice[0] == "lsk":''', '''def _gemm(x, w, choice, state, pdl, pf=0, bnd=None, mom=None):
    if choice[0] == "lt":
        if bnd is None and mom is None:
            out = _lt_gemm(x, w, choice, state)
            if out is not None:
                return out
        choice = choice[2]
    if choice[0] == "lsk":''')
# plan formatting
rep('''def _fmt_choice(c):
    if c[0] == "lsk":''', '''def _fmt_choice(c):
    if c[0] == "lt":
        return f"LT{c[1][3]}"
    if c[0] == "lsk":''')

TAIL = '''
# ============================================================================ round o9d: LAB13 (prepare only)
LAB13 = True
LAB13_ADOPT = True
LAB13_NREQ = 16
LAB13_FORCE_LOCAL = False  # local testing only
_LT_PROJ = (("qkv", "qkv_gate"), ("o", "o"), ("pooler", "pooler"), ("unpooler", "unpooler"))


def _lt_time(fn, flush, reps=21):
    return _graph_time(fn, flush, reps=reps)


def _lab13(state):
    t0 = time.time()
    mod = _lt_module()
    if mod is None:
        return
    dev = state["qkv_gate"].device
    state["lt"] = {"algos": {}, "ws": torch.empty(LT_WS_BYTES, dtype=torch.uint8, device=dev)}
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(1313)
    lines, best = [], {}
    for M in (128, 256):
        for proj, wk in _LT_PROJ:
            w = state[wk]
            N, K = w.shape
            try:
                algos = mod.lt_algos(M, N, K, LAB13_NREQ, LT_WS_BYTES)
            except Exception as e:  # noqa: BLE001
                lines.append(f"[lab13] M{M} {proj}: heuristic ERR {str(e)[:80]}")
                continue
            state["lt"]["algos"][(M, N, K)] = algos
            x = (torch.randn((M, K), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
            ref = F.linear(x, w)
            res = {"F.linear": _lt_time(lambda: F.linear(x, w), flush)}
            wt = state["wT"].get((w.data_ptr(), N, K))
            if wt is not None:
                res["mm(wT)"] = _lt_time(lambda: torch.mm(x, wt), flush)
            ok = []
            for i in range(algos.shape[0]):
                ch = ("lt", (M, N, K, i), ("cublas",))
                try:
                    y = _lt_gemm(x, w, ch, state)
                    torch.cuda.synchronize()
                    e = _rel(y, ref)
                    if not e < 1e-2:
                        lines.append(f"[lab13] M{M} {proj} a{i}: BAD rel {e:.1e}")
                        continue
                    res[f"a{i}"] = _lt_time(lambda: _lt_gemm(x, w, ch, state), flush)
                    ok.append(i)
                except Exception as e:  # noqa: BLE001
                    lines.append(f"[lab13] M{M} {proj} a{i}: ERR {type(e).__name__}: {str(e)[:60]}")
                    torch.cuda.synchronize()
            if ok:
                bi = min(ok, key=lambda i: res[f"a{i}"])
                best[(M, proj)] = (bi, res[f"a{bi}"])
                try:
                    lines.append(f"[lab13] M{M} {proj} attrs " + " ".join(
                        f"a{i}={tuple(int(v) for v in mod.lt_algo_attrs(algos[i]))}" for i in ok))
                except Exception as e:  # noqa: BLE001
                    lines.append(f"[lab13] M{M} {proj} attrs ERR {str(e)[:60]}")
            lines.append(f"[lab13] M{M} {proj} (N{N} K{K}, {algos.shape[0]} algos): " + " ".join(
                f"{k}={v:.1f}" for k, v in sorted(res.items(), key=lambda kv: kv[1])))
            del x, ref
    del flush
    print(f"[lab13] standalone {time.time() - t0:.1f}s")
    print("\\n".join(lines), flush=True)
    # in-layer A/B (adopting): base | lt = the best standalone algorithm of every projection at the bucket's T
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines = []
    for b, M in ((128, 128), (256, 256)):
        if _over_guard():
            lines.append(f"[o9d] guard hit before T{b}")
            break
        base = dict(state["plans"][b])
        lt = dict(base)
        for proj, wk in _LT_PROJ:
            if (M, proj) in best:
                N, K = state[wk].shape
                fb = base[proj] if base[proj][0] != "lt" else base[proj][2]
                lt[proj] = ("lt", (M, N, K, best[(M, proj)][0]), fb)
        cands = [("base", base), ("lt", lt)]
        for proj, _ in _LT_PROJ:  # leave-one-out: which projections carry the gain
            if lt[proj] is not base[proj] and lt[proj][0] == "lt":
                cands.append((f"lt-{proj}", dict(lt, **{proj: base[proj]})))
        try:
            state["plans"][b] = _ab8(state, b, cands, flush, lines, "o9d", ("sliding", "full"), adopt=LAB13_ADOPT)
        except Exception as e:  # noqa: BLE001
            lines.append(f"[o9d] T{b} ERR {type(e).__name__}: {str(e)[:100]}")
            state["plans"][b] = base
    del flush
    print(f"[lab13] total {time.time() - t0:.1f}s")
    print("\\n".join(lines), flush=True)
    print("[plans_o9d] " + repr({b: {k: state["plans"][b][k] for k in ("qkv", "o", "pooler", "unpooler")}
                                 for b in (128, 256)}), flush=True)
    if not any(c[0] == "lt" for p in state["plans"].values() for c in p.values() if isinstance(c, tuple) and c):
        state["lt"] = None


'''
FROZEN = '''
# ============================================================================ round o9d FROZEN: cuBLASLt algorithms
LT_PROJ = (("qkv", "qkv_gate"), ("o", "o"), ("pooler", "pooler"), ("unpooler", "unpooler"))
LT_FROZEN = @@LTF@@


def _lt_setup(state):
    """Rebuild each frozen algorithm for its exact (M, N, K), check it against F.linear here, route it."""
    if not LT_FROZEN or torch.cuda.get_device_capability(state["qkv_gate"].device)[0] != 9:
        return
    mod = _lt_module()
    if mod is None:
        return
    dev = state["qkv_gate"].device
    state["lt"] = {"algos": {}, "ws": torch.empty(LT_WS_BYTES, dtype=torch.uint8, device=dev)}
    gen = torch.Generator(device=dev).manual_seed(1717)
    msg = []
    for b, ent in sorted(LT_FROZEN.items()):
        plan = state["plans"].get(b)
        if plan is None:
            continue
        for proj, attrs in sorted(ent.items()):
            w = state[dict(LT_PROJ)[proj]]
            N, K = w.shape
            why = ""
            try:
                blob = mod.lt_algo_build(b, N, K, torch.tensor(attrs, dtype=torch.int64))
                if blob.numel() != 72:
                    why = "rejected by cuBLASLt"
                else:
                    state["lt"]["algos"][(b, N, K)] = blob.view(1, 72)
                    ch = ("lt", (b, N, K, 0), plan[proj] if plan[proj][0] != "lt" else plan[proj][2])
                    x = (torch.randn((b, K), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
                    y = _lt_gemm(x, w, ch, state)
                    ref = F.linear(x, w)
                    torch.cuda.synchronize()
                    e = _rel(y, ref) if y is not None else float("inf")
                    if not (e < 1e-2 and bool(torch.isfinite(y).all())):
                        why = f"check rel {e:.1e}"
                    else:
                        plan[proj] = ch
            except Exception as ex:  # noqa: BLE001
                why = f"{type(ex).__name__}: {str(ex)[:60]}"
                torch.cuda.synchronize()
            msg.append(f"T{b} {proj}: " + (f"kept ({why})" if why else "lt"))
    if not any(c[0] == "lt" for p in state["plans"].values() for c in p.values() if isinstance(c, tuple) and c):
        state["lt"] = None
    print("[lt] " + "; ".join(msg), flush=True)


'''
if mode == "frozen":
    rep("# ============================================================================ API\n",
        FROZEN.replace("@@LTF@@", repr(eval(sys.argv[4]))) +  # noqa: S307
        "# ============================================================================ API\n")
    rep('''    if any(p.get("a9_s") or p.get("a9_f") for p in state["plans"].values()):
        _a9_gate(state)''', '''    _lt_setup(state)
    if any(p.get("a9_s") or p.get("a9_f") for p in state["plans"].values()):
        _a9_gate(state)''')
    open(outp, "w").write(src)
    print("ok", outp)
    sys.exit(0)
rep("# ============================================================================ API\n",
    TAIL + "# ============================================================================ API\n")
rep('''    if any(p.get("a9_s") or p.get("a9_f") for p in state["plans"].values()):
        _a9_gate(state)''', '''    if LAB13 and (torch.cuda.get_device_capability(dev)[0] == 9 or LAB13_FORCE_LOCAL):
        plans0o13 = {b: dict(p) for b, p in state["plans"].items()}
        try:
            _lab13(state)
        except Exception as e:  # noqa: BLE001
            print(f"[lab13] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = plans0o13
            state["lt"] = None
    if any(p.get("a9_s") or p.get("a9_f") for p in state["plans"].values()):
        _a9_gate(state)''')
open(outp, "w").write(src)
print("ok", outp)
