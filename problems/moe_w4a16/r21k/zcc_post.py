

# =============================================================================================== r21k: zcc
# K1/K2 are byte-for-byte the r20 route. Only K3 changes: CL small CTAs per token form a cluster, each handles
# 4096/CL columns, and eight norm partials per token are exchanged through distributed shared memory.
ZCC_CLS = (2, 4)
ZCC_BUCKETS = (1, 4, 8, 16, 32)
ZCC_MAX_BS = 64

assert "#include <cuda_bf16.h>" in CUDA_SRC
CUDA_SRC = CUDA_SRC.replace("#include <cuda_bf16.h>", "#include <cooperative_groups.h>\n#include <cuda_bf16.h>", 1)
assert "}  // namespace moe" in CUDA_SRC
CUDA_SRC = CUDA_SRC.replace("}  // namespace moe", r"""
template <int CL>
__global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(512 / CL) moe_combine_cl(GemmArgs a) {
  constexpr int NT = 512 / CL, NW = NT / 32;
  __shared__ float s_red[NW][8];
  __shared__ float s_cta[8], s_fin[8];
  cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
  const int t = blockIdx.x / CL, rank = blockIdx.x % CL;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ct = rank * NT + tid;
  int lid[8], ex[8];
  float gw[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    const int e = __ldg(a.ids + t * 8 + s) - a.lstart;
    ex[s] = e;
    lid[s] = ((unsigned)e < (unsigned)a.lcount) ? 1 : 0;
    gw[s] = 0.f;
  }
#pragma unroll
  for (int s = 0; s < 8; s++) {
    if (lid[s]) {
      const float g = __ldg(a.topw + t * 8 + s);
      bool first = true;
#pragma unroll
      for (int q = 0; q < s; q++) {
        if (first && lid[q] && ex[q] == ex[s]) {
          gw[q] += g;
          first = false;
        }
      }
      if (first) gw[s] += g;
      else lid[s] = 0;
    }
  }
  const uint4 nraw = __ldg(reinterpret_cast<const uint4*>(a.nwb) + ct);
  const float4 n0 = nw1p4(make_uint2(nraw.x, nraw.y));
  const float4 n1 = nw1p4(make_uint2(nraw.z, nraw.w));
  if (a.pdl) griddep_wait();
  if (a.rdy != nullptr && t == 0 && rank == 0 && tid < 32) a.rdy[tid] = 0;
  float z[8][8], ss[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0;
    if (lid[s]) {
      const float4* yp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(a.out) + (size_t)(t * 8 + s) * HD) + ct * 2;
      v0 = ld_dep_f4(yp);
      v1 = ld_dep_f4(yp + 1);
    }
    z[s][0] = v0.x; z[s][1] = v0.y; z[s][2] = v0.z; z[s][3] = v0.w;
    z[s][4] = v1.x; z[s][5] = v1.y; z[s][6] = v1.z; z[s][7] = v1.w;
    z[s][0] *= n0.x; z[s][1] *= n0.y; z[s][2] *= n0.z; z[s][3] *= n0.w;
    z[s][4] *= n1.x; z[s][5] *= n1.y; z[s][6] *= n1.z; z[s][7] *= n1.w;
    ss[s] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss[s] += z[s][i] * z[s][i];
  }
#pragma unroll
  for (int s = 0; s < 8; s++) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], o);
  }
  if (lane == 0) {
#pragma unroll
    for (int s = 0; s < 8; s++) s_red[warp][s] = ss[s];
  }
  __syncthreads();
  if (warp == 0 && lane < 8) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) v += s_red[w][lane];
    s_cta[lane] = v;
  }
  cluster.sync();
  if (warp == 0 && lane < 8) {
    float v = 0.f;
#pragma unroll
    for (int r = 0; r < CL; r++) v += *cluster.map_shared_rank(s_cta + lane, r);
    s_fin[lane] = rsqrtf(v * (1.f / HD) + 1e-8f);
  }
  __syncthreads();
  float o[8];
#pragma unroll
  for (int i = 0; i < 8; i++) o[i] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; s++) {
    if (lid[s]) {
      const float f = gw[s] * s_fin[s];
#pragma unroll
      for (int i = 0; i < 8; i++) o[i] += f * z[s][i];
    }
  }
  uint4 pk;
  __nv_bfloat162 b0 = __floats2bfloat162_rn(o[0], o[1]), b1 = __floats2bfloat162_rn(o[2], o[3]);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(o[4], o[5]), b3 = __floats2bfloat162_rn(o[6], o[7]);
  pk.x = *reinterpret_cast<uint32_t*>(&b0); pk.y = *reinterpret_cast<uint32_t*>(&b1);
  pk.z = *reinterpret_cast<uint32_t*>(&b2); pk.w = *reinterpret_cast<uint32_t*>(&b3);
  reinterpret_cast<uint4*>(a.fout + (size_t)t * HD)[ct] = pk;
}

}  // namespace moe""", 1)

assert "void combine(torch::Tensor ids" in HOST_TMPL
HOST_TMPL = HOST_TMPL.replace("void combine(torch::Tensor ids", r"""
void combine_cl(int64_t cl, torch::Tensor ids, torch::Tensor topw, torch::Tensor y, torch::Tensor nw, torch::Tensor out,
                int64_t lstart, int64_t lcount, bool pdl, torch::Tensor rdy, int64_t nrdy) {
  TORCH_CHECK(cl == 2 || cl == 4, "combine_cl: CL 2 or 4");
  TORCH_CHECK(nw.scalar_type() == at::kBFloat16, "combine_cl: post_norm_w must be bf16");
  moe::GemmArgs a = {};
  a.ids = ids.data_ptr<int>();
  a.topw = topw.data_ptr<float>();
  a.out = y.data_ptr();
  a.nwb = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
  a.fout = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.bs = (int)ids.size(0);
  a.lstart = (int)lstart;
  a.lcount = (int)lcount;
  a.pdl = pdl ? 1 : 0;
  a.rdy = nrdy ? rdy.data_ptr<int>() : nullptr;
  const void* fn = cl == 2 ? (const void*)moe::moe_combine_cl<2> : (const void*)moe::moe_combine_cl<4>;
  void* args[] = {&a};
  moe::launch(fn, (int)cl * a.bs, 512 / (int)cl, 0, pdl, at::cuda::getCurrentCUDAStream(), args);
}

void combine(torch::Tensor ids""", 1)
PYBIND = PYBIND.replace('m.def("combine", &combine);', 'm.def("combine_cl", &combine_cl);\nm.def("combine", &combine);', 1)


def _zcc_run(x, ids, topw, state, b, cl, lstart, lcount):
    ch = _pick(state, x.shape[0])
    v1, c1, v2, c2, pdl = ch[:5]
    df, fl = _dfl(pdl), _dff(pdl)
    x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _knobs(ch)
    bs = x.shape[0]
    inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, HD), dtype=torch.bfloat16, device=x.device)
    _gemm1(state, v1, _grid(v1, bs, c1), ids, x, inter, lstart, lcount, False, x1, pf1, pm, ev1, w2kb, w2when,
           dflow=df, dfl=fl)
    _gemm2(state, v2, _grid(v2, bs, c2), ids, inter, y, lstart, lcount, bool(pdl & 1), x2, pf2, pm, ev2,
           dflow=df, v1=v1)
    _EXT.combine_cl(cl, ids, topw, y, state["norm_w"], out, lstart, lcount, bool(pdl & 1), state["rdy"], 32 if df else 0)
    return out


_prepare_zcc_prior = prepare
_run_chunk_zcc_prior = _run_chunk


def prepare(weights):
    state = _prepare_zcc_prior(weights)
    state["zcc"] = {cl: {} for cl in ZCC_CLS}
    state["zcc_cl"] = 4
    if state.get("mode") != "fused":
        return state
    dev = weights["w13"].device
    for cl in ZCC_CLS:
        for b in ZCC_BUCKETS:
            try:
                lo = 1 if b == 1 else max(1, int(b / 1.42) + 1)
                hi = {1: 1, 4: 5, 8: 11, 16: 22, 32: ZCC_MAX_BS}[b]
                sizes = sorted({lo, min(max(lo, b), hi), hi})
                for bs, dist in ((sizes[0], "normal"), (sizes[len(sizes) // 2], "skewed"), (sizes[-1], "normal")):
                    d = _synth(bs, 6767 + bs, dist, dev)
                    got = _zcc_run(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, b, cl, 0, 32)
                    torch.cuda.synchronize()
                    err = _rel(got, _ref_out(d, weights))
                    if not (err < 1e-2) or not bool(torch.isfinite(got).all()):
                        raise RuntimeError(f"zcc{cl} self-test bs={bs} {dist}: {err:.3e}")
                d = _synth(b, 6868 + b, "normal", dev)
                run = lambda: _zcc_run(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, b, cl, 0, 32)
                ref = run().float()
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    run()
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    o = run()
                g.replay()
                g.replay()
                torch.cuda.synchronize()
                if not (_rel(o, ref) < 1e-3):
                    raise RuntimeError(f"zcc{cl} graph replay differs")
                del g
                dd = _synth(hi, 6969 + b, "normal", dev)
                worst = 0.0
                for bs in range(lo, hi + 1):
                    xx = dd["hidden_states"][:bs]
                    ii = dd["topk_ids"][:bs].contiguous()
                    ww = dd["topk_weights"][:bs].contiguous()
                    got = _zcc_run(xx, ii, ww, state, b, cl, 0, 32)
                    err = _rel(got, _run_chunk_zcc_prior(xx, ii, ww, state, 0, 32))
                    if not (err < 1e-2) or not bool(torch.isfinite(got).all()):
                        raise RuntimeError(f"zcc{cl} sweep bs={bs}: {err:.3e}")
                    worst = max(worst, err)
                state["zcc"][cl][b] = True
                _log(f"[zcc{cl}] bucket {b}: bs {lo}-{hi} sweep ok, worst vs prior {worst:.1e}")
            except Exception as e:  # noqa: BLE001
                torch.cuda.synchronize()
                state["rdy"].zero_()
                _log(f"[zcc{cl}] bucket {b} keeps prior route ({type(e).__name__}: {str(e)[:240]})")
    return state


def _run_chunk(x, ids, topw, state, lstart, lcount):
    bs = x.shape[0]
    b = _bucket(bs)
    cl = state.get("zcc_cl", 4)
    if bs <= ZCC_MAX_BS and state.get("zcc", {}).get(cl, {}).get(b, False):
        return _zcc_run(x, ids, topw, state, b, cl, lstart, lcount)
    return _run_chunk_zcc_prior(x, ids, topw, state, lstart, lcount)
