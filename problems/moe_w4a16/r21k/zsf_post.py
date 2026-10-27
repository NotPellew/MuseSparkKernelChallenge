

# ---- r21k zsf control: the same deterministic z/rstd K2, but a separate flat PDL combine (no grid barrier/coop).
def _zsf_patch(old, new, count=1):
    global CUDA_SRC
    assert CUDA_SRC.count(old) == count, (old[:100], CUDA_SRC.count(old), count)
    CUDA_SRC = CUDA_SRC.replace(old, new)


_zsf_patch("DEV void zc_grid_combine(const GemmArgs& a) {\n  zc_grid_sync(a.zc_bar, gridDim.x);",
           "DEV void zc_flat_combine(const GemmArgs& a) {")
_zsf_patch("// gemm1+SwiGLU -> grid barrier (W2 loads already in flight) -> gemm2 (z and per-pair sum z^2) -> barrier -> combine.",
           "template <int NW>\n"
           "DEV void zc_grid_combine(const GemmArgs& a) {\n"
           "  zc_grid_sync(a.zc_bar, gridDim.x);\n"
           "  zc_flat_combine<NW>(a);\n"
           "}\n"
           "template <int NW>\n"
           "__global__ void __launch_bounds__(NW * 32) moe_zc_flat(GemmArgs a) {\n"
           "  griddep_wait();\n"
           "  zc_flat_combine<NW>(a);\n"
           "}\n\n"
           "// gemm1+SwiGLU -> grid barrier (W2 loads already in flight) -> gemm2 (z and per-pair sum z^2) -> barrier -> combine.")
_zsf_patch("  if constexpr (ZC) zc_grid_combine<NW>(a);",
           "  if constexpr (ZC) { if (a.zc_bar) zc_grid_combine<NW>(a); }")

assert "void combine(torch::Tensor ids" in HOST_TMPL
HOST_TMPL = HOST_TMPL.replace("void combine(torch::Tensor ids", r"""
void gemm_zf(int64_t vi, int64_t grid, torch::Tensor ids, torch::Tensor wq, torch::Tensor wsf, torch::Tensor gsc,
             torch::Tensor inter, torch::Tensor z, torch::Tensor zrow, int64_t lstart, int64_t lcount, int64_t nrb,
             bool pdl, int64_t dflow, torch::Tensor rdy, int64_t k1nt8, int64_t k1adapt, int64_t k1nrbg,
             torch::Tensor topw, torch::Tensor nw, torch::Tensor fout, torch::Tensor part, torch::Tensor rstd,
             torch::Tensor cnt) {
  const moe::Variant& v = moe::VARIANTS[vi];
  TORCH_CHECK(!v.gated, "gemm_zf: K2 variant required");
  TORCH_CHECK(nw.scalar_type() == at::kBFloat16, "gemm_zf: post_norm_w must be bf16");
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
  a.zc_bar = nullptr;
  void* args[] = {&a};
  moe::launch((const void*)v.fn, (int)grid, moe::nthreads(v), moe::smem_bytes(v, a.bs), pdl,
              at::cuda::getCurrentCUDAStream(), args, false);
}

void combine_zc(torch::Tensor ids, torch::Tensor topw, torch::Tensor z, torch::Tensor rstd, torch::Tensor out,
                int64_t lstart, int64_t lcount, torch::Tensor rdy) {
  moe::GemmArgs a = {};
  a.ids = ids.data_ptr<int>();
  a.topw = topw.data_ptr<float>();
  a.out = z.data_ptr();
  a.ssq = rstd.data_ptr<float>();
  a.fout = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.bs = (int)ids.size(0);
  a.lstart = (int)lstart;
  a.lcount = (int)lcount;
  a.rdy = rdy.data_ptr<int>();
  void* args[] = {&a};
  moe::launch((const void*)moe::moe_zc_flat<4>, 4 * a.bs, 128, 0, true, at::cuda::getCurrentCUDAStream(), args);
}

void combine(torch::Tensor ids""", 1)
PYBIND = PYBIND.replace('m.def("combine", &combine);', 'm.def("gemm_zf", &gemm_zf);\nm.def("combine_zc", &combine_zc);\nm.def("combine", &combine);', 1)

ZF_BUCKETS = ZC_BUCKETS


def _zf_run(x, ids, topw, state, b, lstart, lcount):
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
    _EXT.gemm_zf(v2, _grid(v2, bs, c2), ids, state["w2_q"], state["w2_s"], state["w2_gs"], inter, z,
                 state["zrow"], lstart, lcount, state["w2_nrb"], bool(pdl & 1), df, state["rdy"],
                 VARIANTS[v1][3], VARIANTS[v1][8], _k1nrbg(state, v1, df), topw, state["norm_w"], out,
                 part, rstd, state["zc_cnt"])
    _EXT.combine_zc(ids, topw, z, rstd, out, lstart, lcount, state["rdy"])
    return out


_prepare_zsf = prepare
_run_chunk_zsf_prior = _run_chunk


def prepare(weights):
    state = _prepare_zsf(weights)
    state["zf"] = {}
    if state.get("mode") != "fused" or not state.get("sf_fast", False):
        return state
    dev = weights["w13"].device
    for b in ZF_BUCKETS:
        try:
            lo = 1 if b == 1 else max(1, int(b / 1.42) + 1)
            hi = {1: 1, 4: 5, 8: 11, 16: 22, 32: ZC_MAX_BS}[b]
            sizes = sorted({lo, min(max(lo, b), hi), hi})
            for bs, dist in ((sizes[0], "normal"), (sizes[len(sizes) // 2], "skewed"), (sizes[-1], "normal")):
                d = _synth(bs, 6464 + bs, dist, dev)
                got = _zf_run(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, b, 0, 32)
                torch.cuda.synchronize()
                err = _rel(got, _ref_out(d, weights))
                if not (err < 1e-2) or not bool(torch.isfinite(got).all()):
                    raise RuntimeError(f"zsf self-test bs={bs} {dist}: {err:.3e}")
            d = _synth(b, 6565 + b, "normal", dev)
            run = lambda: _zf_run(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, b, 0, 32)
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
                raise RuntimeError("zsf graph replay differs")
            del g
            dd = _synth(hi, 6666 + b, "normal", dev)
            worst = 0.0
            for bs in range(lo, hi + 1):
                xx = dd["hidden_states"][:bs]
                ii = dd["topk_ids"][:bs].contiguous()
                ww = dd["topk_weights"][:bs].contiguous()
                got = _zf_run(xx, ii, ww, state, b, 0, 32)
                err = _rel(got, _run_chunk_zc_r20(xx, ii, ww, state, 0, 32))
                if not (err < 1e-2) or not bool(torch.isfinite(got).all()):
                    raise RuntimeError(f"zsf sweep bs={bs}: {err:.3e}")
                worst = max(worst, err)
            torch.cuda.synchronize()
            if int(state["rdy"].abs().sum()) or int(state["zc_cnt"].abs().sum()):
                raise RuntimeError("zsf scratch not reset")
            state["zf"][b] = True
            _log(f"[zsf] bucket {b}: bs {lo}-{hi} sweep ok, worst vs r20 {worst:.1e}")
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            _zc_reset(state)
            _log(f"[zsf] bucket {b} keeps r20_fc ({type(e).__name__}: {str(e)[:240]})")
    return state


def _run_chunk(x, ids, topw, state, lstart, lcount):
    bs = x.shape[0]
    b = _bucket(bs)
    if bs <= ZC_MAX_BS and state.get("zf", {}).get(b, False):
        return _zf_run(x, ids, topw, state, b, lstart, lcount)
    return _run_chunk_zsf_prior(x, ids, topw, state, lstart, lcount)
