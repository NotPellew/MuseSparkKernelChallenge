

# ======== appended: lt_r10_lean.py (dev/r10: frozen algorithms only)
# ================================================================ lt: cuBLASLt with an explicit algorithm at m = 128 / 256
# The BF16 m >= 128 shapes run cuBLAS's default heuristic (F.linear / mm on W^T / addmm). cuBLASLt can run any of its
# other algorithms for the same GEMM (same BF16 inputs, FP32 compute, BF16 output): a (layer, bucket) uses one only at
# exactly the bucket's m (other m of the bucket keep the incumbent), only if it is at least as precise as F.linear here
# (rel. error vs FP64 <= max(PREC_FLOOR, PREC_RATIO x F.linear's), finite, one-hot probe rows exact) and only if an
# in-prepare cold-L2 graph-replay A/B on the H200 (lab check, dev/r10) showed it faster. Frozen algorithms are rebuilt from their config
# attributes (cublasLtMatmulAlgoInit + ConfigSetAttribute + AlgoCheck); any that this GPU / library rejects keeps the
# incumbent. Host-only C++ (cpp_sources): cuBLASLt entry points via dlsym from the library torch already loaded.
_LT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <cstring>
#include <dlfcn.h>
#define LT_FNS(X) X(Matmul) X(MatmulAlgoCheck) X(MatmulAlgoConfigGetAttribute) X(MatmulAlgoConfigSetAttribute) X(MatmulAlgoInit) X(MatmulDescCreate) X(MatmulDescSetAttribute) X(MatrixLayoutCreate)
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
std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, LtDesc> g_desc;

void ck(cublasStatus_t s, const char* w) { TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cublasLt ", w, ": ", (int)s); }

// y[M, N] (row-major) = x[M, K] (row-major) . W^T. Column-major view: C[N, M] = op(A) . B with B = x as [K, M].
// wt = 0: A = W [N, K] row-major = col-major [K, N], op T.  wt = 1: A = W^T [K, N] row-major = col-major [N, K], op N.
LtDesc& desc(int64_t M, int64_t N, int64_t K, int64_t wt) {
  auto key = std::make_tuple(M, N, K, wt);
  auto it = g_desc.find(key);
  if (it != g_desc.end()) return it->second;
  LtDesc d;
  ck(LTF(MatmulDescCreate)(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
  cublasOperation_t ta = wt ? CUBLAS_OP_N : CUBLAS_OP_T, tb = CUBLAS_OP_N;
  ck(LTF(MatmulDescSetAttribute)(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "transa");
  ck(LTF(MatmulDescSetAttribute)(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "transb");
  if (wt) {
    ck(LTF(MatrixLayoutCreate)(&d.a, CUDA_R_16BF, (uint64_t)N, (uint64_t)K, (int64_t)N), "layout a");
  } else {
    ck(LTF(MatrixLayoutCreate)(&d.a, CUDA_R_16BF, (uint64_t)K, (uint64_t)N, (int64_t)K), "layout a");
  }
  ck(LTF(MatrixLayoutCreate)(&d.b, CUDA_R_16BF, (uint64_t)K, (uint64_t)M, (int64_t)K), "layout b");
  ck(LTF(MatrixLayoutCreate)(&d.c, CUDA_R_16BF, (uint64_t)N, (uint64_t)M, (int64_t)N), "layout c");
  return g_desc.emplace(key, d).first->second;
}
}  // namespace

// config attributes of an algorithm blob: id, tile, splitK, reduction, cta swizzling, custom option, stages, inner
// shape, cluster shape (int64 each) -> a frozen file rebuilds exactly this algorithm with lt_algo_build
torch::Tensor lt_algo_attrs(torch::Tensor algo) {
  cublasLtMatmulAlgo_t a;
  std::memcpy(&a, algo.data_ptr<uint8_t>(), 64);
  auto out = torch::zeros({(int64_t)9}, torch::kInt64);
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

// rebuild an algorithm from its config attributes for this (M, N, K, wt); [72] blob, or empty if cuBLASLt rejects it
torch::Tensor lt_algo_build(int64_t M, int64_t N, int64_t K, int64_t wt, torch::Tensor attrs) {
  const int64_t* v = attrs.data_ptr<int64_t>();
  LtDesc& d = desc(M, N, K, wt);
  cublasLtHandle_t h = at::cuda::getCurrentCUDABlasLtHandle();
  cublasLtMatmulAlgo_t a;
  if (LTF(MatmulAlgoInit)(h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                          (int)v[0], &a) != CUBLAS_STATUS_SUCCESS)
    return torch::zeros({(int64_t)0}, torch::kUInt8);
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
  if (!ok) return torch::zeros({(int64_t)0}, torch::kUInt8);
  cublasLtMatmulHeuristicResult_t r;
  if (LTF(MatmulAlgoCheck)(h, d.op, d.a, d.b, d.c, d.c, &a, &r) != CUBLAS_STATUS_SUCCESS || r.state != CUBLAS_STATUS_SUCCESS)
    return torch::zeros({(int64_t)0}, torch::kUInt8);
  auto out = torch::zeros({(int64_t)72}, torch::kUInt8);
  std::memcpy(out.data_ptr<uint8_t>(), &a, 64);
  uint64_t w = r.workspaceSize;
  std::memcpy(out.data_ptr<uint8_t>() + 64, &w, 8);
  return out;
}

// y = x . W^T with algorithm blob `algo`; w is W [N, K] (wt = 0) or W^T [K, N] (wt = 1)
void lt_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor algo, torch::Tensor ws, int64_t wt) {
  const int64_t M = x.size(0), K = x.size(1), N = wt ? w.size(1) : w.size(0);
  TORCH_CHECK(algo.numel() == 72 && algo.device().is_cpu(), "lt_gemm: algo blob");
  LtDesc& d = desc(M, N, K, wt);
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
_LT_DECL = ("torch::Tensor lt_algo_attrs(torch::Tensor algo);\n"
            "torch::Tensor lt_algo_build(int64_t M, int64_t N, int64_t K, int64_t wt, torch::Tensor attrs);\n"
            "void lt_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor algo, torch::Tensor ws, "
            "int64_t wt);")
_LT = {"mod": None, "err": None}
LT_WS_BYTES = 32 * 2**20
LT_FROZEN: dict = {}  # (layer, m) -> (wt, (id, tile, splitK, reduction, swizzle, custom, stages, inner, cluster))


def _lt_module():
    if _LT["mod"] is None and _LT["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            t0 = time.time()
            tag = hashlib.sha1(_LT_SRC.encode()).hexdigest()[:12]
            # host-only code, compiled as C++ (the judge's nvcc front end crashed on host STL code in a .cu file)
            _LT["mod"] = load_inline(name=f"okc_lt_{tag}", cpp_sources=[_LT_DECL, _LT_SRC], with_cuda=True,
                                     functions=["lt_algo_attrs", "lt_algo_build", "lt_gemm"],
                                     verbose=False)
            print(f"[lt] built in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            txt = str(e)
            errs = [ln for ln in txt.splitlines() if "error" in ln.lower()][:6]
            _LT["err"] = f"{type(e).__name__}: " + (" | ".join(errs) if errs else txt[-600:])
            print(f"[lt] build failed: {_LT['err'][:1500]}", flush=True)
    return _LT["mod"]


def _lt_wmat(state, layer, wt):
    if not wt:
        return state[layer]
    wts = state.setdefault("lt_wt", {})
    if layer not in wts:
        wts[layer] = state.get("wt", {}).get(layer)
        if wts[layer] is None:
            wts[layer] = state[layer].t().contiguous()  # same BF16 values, transposed layout
    return wts[layer]


_run_lt_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "lt":
        mm, wt, key = choice[1]
        lt = state.get("lt")
        blob = lt["algos"].get(key) if lt is not None else None
        w = _lt_wmat(state, layer, wt) if blob is not None else None
        if blob is None or x.shape[0] != mm or not x.is_contiguous() or (w.shape[1] if wt else w.shape[0]) != n:
            b = next((bb for bb in M_BUCKETS if x.shape[0] <= bb), M_BUCKETS[-1])
            inc = state.get("lt_inc", {}).get((layer, b), _default_choice(layer, x.shape[0]))
            return _run_lt_base(inc, layer, x, n, state, slot)
        y = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
        _LT["mod"].lt_gemm(x, w, y, blob, lt["ws"], wt)
        return y
    return _run_lt_base(choice, layer, x, n, state, slot)


_fmt_lt_base = _fmt


def _fmt(c):
    if c[0] == "lt":
        a = c[1][2][3]
        return f"LT{'t' if c[1][1] else ''}:{a[0]}/{a[1]}/k{a[2]}r{a[3]}/s{a[4]}c{a[5]}/st{a[6]}/cl{a[8]}"
    return _fmt_lt_base(c)


_LT_REF: dict = {}


def _lt_err(c, layer, m, n, state, weights, gen):
    """('' if c is at least as precise as F.linear at m (rel err vs FP64, finite, one-hot probe rows exact), else why,
    choice error, F.linear error)."""
    key = (layer, m, n)
    if key not in _LT_REF:
        w = weights[layer][:n]
        x = _synthetic_x(m, w.shape[1], torch.Generator(device=w.device).manual_seed(4242 + m), w.device)
        ref = x.double() @ w.double().T
        rb = ref.to(torch.bfloat16).double()
        eb = float((F.linear(x, w).double() - rb).norm() / rb.norm())
        _LT_REF[key] = (x, ref.to(torch.bfloat16), rb, eb)
    x, refb, rb, eb = _LT_REF[key]
    out = _run(c, layer, x, n, state)
    torch.cuda.synchronize()
    if out.dtype != torch.bfloat16 or tuple(out.shape) != (m, n) or not bool(torch.isfinite(out).all()):
        return "bad output", 0.0, eb
    ec = float((out.double() - rb).norm() / rb.norm())
    if ec > max(PREC_FLOOR, PREC_RATIO * eb):
        return f"err {ec:.1e} > F.linear {eb:.1e}", ec, eb
    pr = torch.arange(0, m, 5, device=x.device)
    if not torch.equal(out[pr], refb[pr]):
        return "probe rows", ec, eb
    return "", ec, eb


def _lt_add(state, layer, m, n, k, wt, blob):
    """Register an algorithm blob; returns the choice tuple."""
    attrs = tuple(int(v) for v in _LT["mod"].lt_algo_attrs(blob).tolist())
    key = (layer, m, wt, attrs)
    state["lt"]["algos"][key] = blob
    return ("lt", (m, wt, key))


def _lt_apply(state, weights):
    gen = torch.Generator(device=weights["router"].device).manual_seed(13579)
    lines = []
    for (layer, m), (wt, attrs) in sorted(LT_FROZEN.items()):
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        try:
            _lt_wmat(state, layer, wt)
            blob = _LT["mod"].lt_algo_build(m, n, k, wt, torch.tensor(attrs, dtype=torch.int64))
            if blob.numel() != 72:
                lines.append(f"{layer[:3]}{m}: rejected here")
                continue
            c = _lt_add(state, layer, m, n, k, wt, blob)
            e, ec, eb = _lt_err(c, layer, m, n, state, weights, gen)
            e = e or _lt_err(c, layer, m, n, state, weights, gen)[0]
        except Exception as ex:  # noqa: BLE001
            e = f"{type(ex).__name__}: {str(ex)[:80]}"
            torch.cuda.synchronize()
        if e:
            lines.append(f"{layer[:3]}{m}: kept {_fmt(state['table'][(layer, m)])} ({e})")
            continue
        state.setdefault("lt_inc", {})[(layer, m)] = state["table"][(layer, m)]
        state["table"][(layer, m)] = c
        lines.append(f"{layer[:3]}{m}: lt {_fmt(c)} err {ec:.1e} (F.linear {eb:.1e})")
    print("[lt] " + "; ".join(lines), flush=True)


def _lt_post(state, weights, t_start):
    if not LT_FROZEN or _lt_module() is None:
        return
    state["lt"] = {"algos": {}, "ws": torch.empty(LT_WS_BYTES, dtype=torch.uint8, device=weights["router"].device)}
    state["lt_wt0"] = set(state.get("wt", {}))  # transposed copies the earlier stages keep (their fallbacks use them)
    _lt_apply(state, weights)
    used = {c[1][2] for c in state["table"].values() if c[0] == "lt"}
    state["lt"]["algos"] = {kk: v for kk, v in state["lt"]["algos"].items() if kk in used}
    if not used:
        state.pop("lt", None)
    _LT_REF.clear()
    inc_items = list(state["table"].items()) + list(state.get("lt_inc", {}).items())
    inc_all = [c for _, c in inc_items]
    keep_t = state.pop("lt_wt0", set()) | {l for (l, _), c in inc_items if c[0] == "cublas_t"}
    state["wt"] = {l: w for l, w in state.get("wt", {}).items() if l in keep_t}
    lw = {c[1][2][0] for c in inc_all if c[0] == "lt" and c[1][1]}
    state["lt_wt"] = {l: w for l, w in state.get("lt_wt", {}).items() if l in lw}
    for (l, m), c in state["table"].items():  # warm every lt entry and its incumbent (other m of the bucket)
        if c[0] == "lt":
            _run(c, l, torch.zeros((m, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
                 _n_for(l, m, weights[l].shape[0]), state)
            _run(c, l, torch.zeros((m - 1, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
                 _n_for(l, m - 1, weights[l].shape[0]), state)
    torch.cuda.synchronize()
    print("[lt-table] " + repr({kk: (c[1][1], c[1][2][3]) for kk, c in sorted(state["table"].items())
                                if c[0] == "lt"}), flush=True)
    print("[table+lt] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())),
          flush=True)


_post_prepare_lt_base = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_lt_base(state, weights, t_start)
    try:
        _lt_post(state, weights, t_start)
    except Exception as e:  # noqa: BLE001
        print(f"[lt] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()


# ======== appended: r10 FROZEN cuBLASLt algorithms (in-prepare A/B winners of lab check 68a48925c9b84b19)
LT_FROZEN = {('pooler', 128): (1, (66, 21, 4, 2, 0, 3, 35, 0, 5)), ('pooler', 256): (0, (66, 135, 1, 0, 0, 2, 35, 0, 7)), ('qkv_gate', 128): (1, (66, 28, 4, 2, 0, 0, 35, 0, 4))}
