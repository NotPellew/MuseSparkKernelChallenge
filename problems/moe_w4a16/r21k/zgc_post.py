

# =============================================================================================== r21k: zgc
# K2 writes z = y * (1 + norm_w), deterministic per-task norm partials elect a tiny last-arriver rstd reduction,
# then every CTA of the cooperative K2 grid shares a flat combine. K1 and both GEMM mainloops are unchanged.
ZC_BIT = 134217728
ZC_BUCKETS = (1, 4, 8, 16, 32)
ZC_MAX_BS = 64
ZC_PARTS = 256


def _zc_patch(old, new, count=1):
    global CUDA_SRC
    assert CUDA_SRC.count(old) == count, (old[:100], CUDA_SRC.count(old), count)
    CUDA_SRC = CUDA_SRC.replace(old, new)


_zc_patch("  int dfl;", "  int dfl;\n  float* zc_part;       // r21k: [bs*8][256] deterministic norm partials\n  unsigned* zc_bar;      // r21k: one-shot grid barrier: arrivals, observers, release")
_zc_patch("DEV void griddep_launch() { asm volatile(\"griddepcontrol.launch_dependents;\" :::); }",
          "DEV void griddep_launch() { asm volatile(\"griddepcontrol.launch_dependents;\" :::); }\n"
          "DEV int zc_atom_add(int* p, int v) {\n"
          "  int old;\n"
          "  asm volatile(\"atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\" : \"=r\"(old) : \"l\"(p), \"r\"(v) : \"memory\");\n"
          "  return old;\n"
          "}")
_zc_patch("          const float z0 = acc[b][n][h] * gs * __ldg(a.nw + row);\n"
          "          const float z1 = acc[b][n][2 + h] * gs * __ldg(a.nw + row + 8);",
          "          const float nw0 = a.zc_part ? 1.f + __bfloat162float(__ldg(a.nwb + row)) : __ldg(a.nw + row);\n"
          "          const float nw8 = a.zc_part ? 1.f + __bfloat162float(__ldg(a.nwb + row + 8)) : __ldg(a.nw + row + 8);\n"
          "          const float z0 = acc[b][n][h] * gs * nw0;\n"
          "          const float z1 = acc[b][n][2 + h] * gs * nw8;")
_zc_patch("        if (valid && g == 0) atomicAdd(a.ssq + p, part);",
          "        if (valid && g == 0) {\n"
          "          if (a.zc_part) a.zc_part[(size_t)p * 256 + ti.rbg * RBG + r] = part;\n"
          "          else atomicAdd(a.ssq + p, part);\n"
          "        }")
_zc_patch("  if (DF == 1 && GATED && a.dflow && ks == 0) {   // r16 DF: this warp stored its part of the task's inter rows",
          "  if (SSQ && !GATED && a.zc_part) {   // r21k: all z / partial stores of this task precede its arrival\n"
          "    __syncthreads();\n"
          "    if (ks == 0 && threadIdx.x < 32) {\n"
          "      if (lane == 0) __threadfence();\n"
          "      __syncwarp();\n"
          "      for (int j = 0; j < TT; j++) {\n"
          "        const int idx = ti.tt * TT + j;\n"
          "        if (idx >= ti.cnt) continue;\n"
          "        const int p = (int)s_tok[ti.tb + idx];\n"
          "        int old = 0;\n"
          "        if (lane == 0) old = zc_atom_add(a.cnt + p, 1);\n"
          "        old = __shfl_sync(0xffffffffu, old, 0);\n"
          "        if (old == NRBG - 1) {\n"
          "          float v = 0.f;\n"
          "          for (int q = lane; q < NRBG * RBG; q += 32) v += a.zc_part[(size_t)p * 256 + q];\n"
          "#pragma unroll\n"
          "          for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n"
          "          if (lane == 0) {\n"
          "            a.ssq[p] = rsqrtf(v * (1.f / HD) + 1e-8f);\n"
          "            a.cnt[p] = 0;\n"
          "          }\n"
          "        }\n"
          "      }\n"
          "    }\n"
          "  }\n"
          "  if (DF == 1 && GATED && a.dflow && ks == 0) {   // r16 DF: this warp stored its part of the task's inter rows")
_zc_patch("// gemm1+SwiGLU -> grid barrier (W2 loads already in flight) -> gemm2 (z and per-pair sum z^2) -> barrier -> combine.",
          "// r21k: one-shot grid barrier. Every CTA observes the release before the observer count can complete;\n"
          "// the last observer restores all three words to zero for the next call.\n"
          "DEV void zc_grid_sync(unsigned* bar, int G) {\n"
          "  __syncthreads();\n"
          "  if (threadIdx.x == 0) {\n"
          "    __threadfence();\n"
          "    if (atomicAdd(bar, 1u) == (unsigned)G - 1u) atomicExch(bar + 2, 1u);\n"
          "    volatile unsigned* release = bar + 2;\n"
          "    while (*release == 0u) __nanosleep(64);\n"
          "    __threadfence();\n"
          "    if (atomicAdd(bar + 1, 1u) == (unsigned)G - 1u) {\n"
          "      bar[0] = 0u;\n"
          "      bar[2] = 0u;\n"
          "      bar[1] = 0u;\n"
          "      __threadfence();\n"
          "    }\n"
          "  }\n"
          "  __syncthreads();\n"
          "}\n\n"
          "template <int NW>\n"
          "DEV void zc_grid_combine(const GemmArgs& a) {\n"
          "  zc_grid_sync(a.zc_bar, gridDim.x);\n"
          "  if (blockIdx.x == 0 && threadIdx.x < 32) a.rdy[threadIdx.x] = 0;\n"
          "  constexpr int NT = NW * 32;\n"
          "  const int G = gridDim.x;\n"
          "  for (int it = (int)blockIdx.x * NT + threadIdx.x; it < a.bs * (HD / 8); it += G * NT) {\n"
          "    const int t = it / (HD / 8), c = (it % (HD / 8)) * 8;\n"
          "    float o[8];\n"
          "#pragma unroll\n"
          "    for (int i = 0; i < 8; i++) o[i] = 0.f;\n"
          "#pragma unroll\n"
          "    for (int s = 0; s < 8; s++) {\n"
          "      const int e = __ldg(a.ids + t * 8 + s) - a.lstart;\n"
          "      if ((unsigned)e >= (unsigned)a.lcount) continue;\n"
          "      bool first = true;\n"
          "#pragma unroll\n"
          "      for (int q = 0; q < s; q++) first = first && (__ldg(a.ids + t * 8 + q) - a.lstart != e);\n"
          "      if (!first) continue;\n"
          "      float gw = __ldg(a.topw + t * 8 + s);\n"
          "#pragma unroll\n"
          "      for (int q = s + 1; q < 8; q++)\n"
          "        if (__ldg(a.ids + t * 8 + q) - a.lstart == e) gw += __ldg(a.topw + t * 8 + q);\n"
          "      const int p = t * 8 + s;\n"
          "      const float f = gw * __ldg(a.ssq + p);\n"
          "      const float4* zp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(a.out) + (size_t)p * HD + c);\n"
          "      const float4 z0 = ld_dep_f4(zp), z1 = ld_dep_f4(zp + 1);\n"
          "      o[0] += f * z0.x; o[1] += f * z0.y; o[2] += f * z0.z; o[3] += f * z0.w;\n"
          "      o[4] += f * z1.x; o[5] += f * z1.y; o[6] += f * z1.z; o[7] += f * z1.w;\n"
          "    }\n"
          "    uint4 pk;\n"
          "    __nv_bfloat162 b0 = __floats2bfloat162_rn(o[0], o[1]), b1 = __floats2bfloat162_rn(o[2], o[3]);\n"
          "    __nv_bfloat162 b2 = __floats2bfloat162_rn(o[4], o[5]), b3 = __floats2bfloat162_rn(o[6], o[7]);\n"
          "    pk.x = *reinterpret_cast<uint32_t*>(&b0); pk.y = *reinterpret_cast<uint32_t*>(&b1);\n"
          "    pk.z = *reinterpret_cast<uint32_t*>(&b2); pk.w = *reinterpret_cast<uint32_t*>(&b3);\n"
          "    *reinterpret_cast<uint4*>(a.fout + (size_t)t * HD + c) = pk;\n"
          "  }\n"
          "}\n\n"
          "// gemm1+SwiGLU -> grid barrier (W2 loads already in flight) -> gemm2 (z and per-pair sum z^2) -> barrier -> combine.")
_zc_patch("  constexpr int DFC = (DSSE / 33554432) % 4;   // r16: + 33554432 = DF-capable build (a.dflow honoured; else compiled out)",
          "  constexpr bool ZC = (DSSE / 134217728) % 2;   // r21k: z epilogue + deterministic rstd + grid-wide combine\n"
          "  constexpr int DFC = (DSSE / 33554432) % 4;   // r16: + 33554432 = DF-capable build (a.dflow honoured; else compiled out)")
_zc_patch("  static_assert(DFC <= 2 && !(DFC == 2 && PT), \"DF build flavour (DFL needs every warp in phase_loop)\");",
          "  static_assert(DFC <= 2 && !(DFC == 2 && PT), \"DF build flavour (DFL needs every warp in phase_loop)\");\n"
          "  static_assert(!ZC || !GATED, \"r21k zgc is a K2 route\");")
_zc_patch("  if (my_nt == 0) {\n    MOE_TIM_END\n    return;\n  }\n  const int lane = threadIdx.x & 31;",
          "  if (my_nt == 0 && !ZC) {\n    MOE_TIM_END\n    return;\n  }\n"
          "  if (my_nt > 0) {\n  const int lane = threadIdx.x & 31;")
_zc_patch("  phase_loop<NW, KS, RB, NT8, DSS, GATED, SFGEN, ADAPT, XLD, false, CPA, XD, XR, U2, LH, PR, DFC>(ring, a, s_int, s_tok, s_red, s_lut, my_nt, NRBG,",
          "  phase_loop<NW, KS, RB, NT8, DSS, GATED, SFGEN, ADAPT, XLD, ZC, CPA, XD, XR, U2, LH, PR, DFC>(ring, a, s_int, s_tok, s_red, s_lut, my_nt, NRBG,")
_zc_patch("  if (MOE_FUSE && !GATED && !PT && !BO && a.fuse) fused_tail<NW>(a, s_int, s_ids8, s_tok, s_flag, s_fred, my_nt, NRBG);\n  MOE_TIM_END",
          "  }\n"
          "  if constexpr (ZC) zc_grid_combine<NW>(a);\n"
          "  if (MOE_FUSE && !GATED && !PT && !BO && a.fuse) fused_tail<NW>(a, s_int, s_ids8, s_tok, s_flag, s_fred, my_nt, NRBG);\n  MOE_TIM_END")

assert "void combine(torch::Tensor ids" in HOST_TMPL
HOST_TMPL = HOST_TMPL.replace("void combine(torch::Tensor ids", r"""
void gemm_zc(int64_t vi, int64_t grid, torch::Tensor ids, torch::Tensor wq, torch::Tensor wsf, torch::Tensor gsc,
             torch::Tensor inter, torch::Tensor z, torch::Tensor zrow, int64_t lstart, int64_t lcount, int64_t nrb,
             bool pdl, int64_t dflow, torch::Tensor rdy, int64_t k1nt8, int64_t k1adapt, int64_t k1nrbg,
             torch::Tensor topw, torch::Tensor nw, torch::Tensor fout, torch::Tensor part, torch::Tensor rstd,
             torch::Tensor cnt, torch::Tensor bar) {
  const moe::Variant& v = moe::VARIANTS[vi];
  TORCH_CHECK(!v.gated, "gemm_zc: K2 variant required");
  TORCH_CHECK(inter.scalar_type() == at::kBFloat16 && z.scalar_type() == at::kFloat && fout.scalar_type() == at::kBFloat16,
              "gemm_zc: inter/z/output dtypes");
  TORCH_CHECK(nw.scalar_type() == at::kBFloat16, "gemm_zc: post_norm_w must be bf16");
  moe::GemmArgs a = {};
  a.ids = ids.data_ptr<int>();
  a.wq = reinterpret_cast<const uint4*>(wq.data_ptr());
  a.wsf = reinterpret_cast<const uint4*>(wsf.data_ptr());
  a.gsc = gsc.data_ptr<float>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr());
  a.out = z.data_ptr();
  a.zrow = reinterpret_cast<const __nv_bfloat16*>(zrow.data_ptr());
  a.bs = (int)ids.size(0);
  a.lstart = (int)lstart;
  a.lcount = (int)lcount;
  a.nrb = (int)nrb;
  a.pdl = pdl ? 1 : 0;
  a.cnt = cnt.data_ptr<int>();
  a.topw = topw.data_ptr<float>();
  a.nwb = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
  a.fout = reinterpret_cast<__nv_bfloat16*>(fout.data_ptr());
  a.ssq = rstd.data_ptr<float>();
  a.rdy = rdy.data_ptr<int>();
  a.dflow = (int)dflow;
  a.k1nt8 = (int)k1nt8;
  a.k1adapt = (int)k1adapt;
  a.k1nrbg = (int)k1nrbg;
  a.zc_part = part.data_ptr<float>();
  a.zc_bar = reinterpret_cast<unsigned*>(bar.data_ptr<int>());
  void* args[] = {&a};
  moe::launch((const void*)v.fn, (int)grid, moe::nthreads(v), moe::smem_bytes(v, a.bs), pdl,
              at::cuda::getCurrentCUDAStream(), args, true);
}

void combine(torch::Tensor ids""", 1)
PYBIND = PYBIND.replace('m.def("combine", &combine);', 'm.def("gemm_zc", &gemm_zc);\nm.def("combine", &combine);', 1)

ZC_VI = {}
for _b in ZC_BUCKETS:
    _k = DEFAULTS[_b][2]
    _v = (_k[0], _k[1], _k[2], _k[3], _k[4] + ZC_BIT, 0, _k[6], 0, _k[5])
    if _v not in VARIANTS:
        VARIANTS.append(_v)
    _ov = _vid(*_k[:5], 0, 0, *_k[5:])
    ZC_VI[_ov] = _vid(*_v[:6], _v[7], _v[8], _v[6])


def _zc_run(x, ids, topw, state, b, lstart, lcount):
    ch = _pick(state, x.shape[0])
    v1, c1, v2, c2, pdl = ch[:5]
    v2 = ZC_VI[v2]
    df, fl = _dfl(pdl), _dff(pdl)
    x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _knobs(ch)
    bs = x.shape[0]
    inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=x.device)
    z = torch.empty((bs * 8, HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, HD), dtype=torch.bfloat16, device=x.device)
    part = torch.empty((bs * 8, ZC_PARTS), dtype=torch.float32, device=x.device)
    rstd = torch.empty((bs * 8,), dtype=torch.float32, device=x.device)
    _gemm1(state, v1, _grid(v1, bs, c1), ids, x, inter, lstart, lcount, False, x1, pf1, pm, ev1, w2kb, w2when,
           dflow=df, dfl=fl)
    _EXT.gemm_zc(v2, _grid(v2, bs, c2), ids, state["w2_q"], state["w2_s"], state["w2_gs"], inter, z,
                 state["zrow"], lstart, lcount, state["w2_nrb"], bool(pdl & 1), df, state["rdy"],
                 VARIANTS[v1][3], VARIANTS[v1][8], _k1nrbg(state, v1, df), topw, state["norm_w"], out,
                 part, rstd, state["zc_cnt"], state["zc_bar"])
    return out


_prepare_zc_r20 = prepare
_run_chunk_zc_r20 = _run_chunk


def _zc_scratch(state, dev):
    if "zc_cnt" not in state:
        state["zc_cnt"] = torch.zeros(BS_CHUNK * 8, dtype=torch.int32, device=dev)
        state["zc_bar"] = torch.zeros(4, dtype=torch.int32, device=dev)


def _zc_reset(state):
    for k in ("rdy", "zc_cnt", "zc_bar"):
        if k in state:
            state[k].zero_()


def prepare(weights):
    state = _prepare_zc_r20(weights)
    state["zc"] = {}
    if state.get("mode") != "fused" or not state.get("sf_fast", False):
        return state
    dev = weights["w13"].device
    _zc_scratch(state, dev)
    for b in ZC_BUCKETS:
        try:
            lo = 1 if b == 1 else max(1, int(b / 1.42) + 1)
            hi = {1: 1, 4: 5, 8: 11, 16: 22, 32: ZC_MAX_BS}[b]
            sizes = sorted({lo, min(max(lo, b), hi), hi})
            for bs, dist in ((sizes[0], "normal"), (sizes[len(sizes) // 2], "skewed"), (sizes[-1], "normal")):
                d = _synth(bs, 6161 + bs, dist, dev)
                got = _zc_run(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, b, 0, 32)
                torch.cuda.synchronize()
                err = _rel(got, _ref_out(d, weights))
                if not (err < 1e-2) or not bool(torch.isfinite(got).all()):
                    raise RuntimeError(f"zgc self-test bs={bs} {dist}: {err:.3e}")
            d = _synth(b, 6262 + b, "normal", dev)
            run = lambda: _zc_run(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, b, 0, 32)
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
                raise RuntimeError("zgc graph replay differs")
            del g
            dsz = list(range(lo, hi + 1))
            dd = _synth(hi, 6363 + b, "normal", dev)
            worst = 0.0
            for bs in dsz:
                xx = dd["hidden_states"][:bs]
                ii = dd["topk_ids"][:bs].contiguous()
                ww = dd["topk_weights"][:bs].contiguous()
                got = _zc_run(xx, ii, ww, state, b, 0, 32)
                err = _rel(got, _run_chunk_zc_r20(xx, ii, ww, state, 0, 32))
                if not (err < 1e-2) or not bool(torch.isfinite(got).all()):
                    raise RuntimeError(f"zgc sweep bs={bs}: {err:.3e}")
                worst = max(worst, err)
            torch.cuda.synchronize()
            if int(state["rdy"].abs().sum()) or int(state["zc_cnt"].abs().sum()) or int(state["zc_bar"].abs().sum()):
                raise RuntimeError("zgc scratch not reset")
            state["zc"][b] = True
            _log(f"[zgc] bucket {b}: bs {lo}-{hi} sweep ok, worst vs r20 {worst:.1e}")
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            _zc_reset(state)
            _log(f"[zgc] bucket {b} keeps r20_fc ({type(e).__name__}: {str(e)[:240]})")
    return state


def _run_chunk(x, ids, topw, state, lstart, lcount):
    bs = x.shape[0]
    b = _bucket(bs)
    if bs <= ZC_MAX_BS and state.get("zc", {}).get(b, False):
        return _zc_run(x, ids, topw, state, b, lstart, lcount)
    return _run_chunk_zc_r20(x, ids, topw, state, lstart, lcount)
