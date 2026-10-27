# ---------------------------------------------------------------------------------- H200 LAB (check only)
# Phase timing of C1's decode and verify kernels: an instrumented copy of the C1 source (thread 0 of each CTA
# writes %globaltimer and clock64 at phase boundaries into a device buffer). Synthetic inputs only; nothing
# here is used by kernel_fn. Appended to a check candidate; never part of a submission.
LAB = True

_PROF_HDR = r'''
__device__ unsigned long long* g_prof = nullptr;
#define PROF(i)                                                                                     \
  do {                                                                                              \
    if (threadIdx.x == 0 && g_prof != nullptr) {                                                    \
      unsigned long long gt_;                                                                       \
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt_)::"memory");                             \
      const long long ck_ = clock64();                                                              \
      const size_t o_ = ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 32 + 2 * (i);               \
      g_prof[o_] = gt_;                                                                             \
      g_prof[o_ + 1] = (unsigned long long)ck_;                                                     \
    }                                                                                               \
  } while (0)
'''

_PROF_SUBS = [
    # dec_kernel
    ("  const int seq = __ldg(p.seq + b);\n  float ifr[4];\n  load_invf(p, tid & 7, ifr);\n  uint4 qraw = make_uint4(0, 0, 0, 0);",
     "  PROF(0);\n  const int seq = __ldg(p.seq + b);\n  float ifr[4];\n  load_invf(p, tid & 7, ifr);\n  uint4 qraw = make_uint4(0, 0, 0, 0);"),
    ("  if (s_id >= nsp) return;\n  const int s_lo = lo + s_id * p.chunk, s_hi = min(s_lo + p.chunk, seq);\n  const int sub",
     "  if (s_id >= nsp) return;\n  PROF(1);\n  const int s_lo = lo + s_id * p.chunk, s_hi = min(s_lo + p.chunk, seq);\n  const int sub"),
    ("    *reinterpret_cast<uint2*>(qs + h * 128 + (col ^ 64)) = make_uint2(0u, 0u);\n  }\n",
     "    *reinterpret_cast<uint2*>(qs + h * 128 + (col ^ 64)) = make_uint2(0u, 0u);\n  }\n  PROF(2);\n"),
    ("  __syncthreads();\n  uint32_t aq[4][4];", "  __syncthreads();\n  PROF(3);\n  uint32_t aq[4][4];"),
    ("    cp_wait<ST - 2>();\n    __syncwarp();\n", "    cp_wait<ST - 2>();\n    __syncwarp();\n    if (i == 0) PROF(4);\n"),
    ("  cp_wait<0>();\n  if (has_new && warp == NW - 1) dec_tile",
     "  cp_wait<0>();\n  PROF(5);\n  if (has_new && warp == NW - 1) dec_tile"),
    ("  finish<16, 128>(p, b, s_id, nsp, fin, flse, vsc, sflag);",
     "  PROF(6);\n  finish<16, 128>(p, b, s_id, nsp, fin, flse, vsc, sflag);"),
    # vf_kernel
    ("  const int seq = __ldg(p.seq + b);\n  float ifr[4];\n  load_invf(p, tid & 7, ifr);\n  uint4 qraw[4];",
     "  PROF(0);\n  const int seq = __ldg(p.seq + b);\n  float ifr[4];\n  load_invf(p, tid & 7, ifr);\n  uint4 qraw[4];"),
    ("  if (s_id >= nsp) return;\n  const int s_lo = lo + s_id * p.chunk, s_hi = min(s_lo + p.chunk, seq);\n  const int ntiles = s_hi > s_lo ? (s_hi - s_lo + 31) >> 5 : 0;\n  const int* ptr = p.pt + (size_t)b * p.stride_pt;\n  const int mytok",
     "  if (s_id >= nsp) return;\n  PROF(1);\n  const int s_lo = lo + s_id * p.chunk, s_hi = min(s_lo + p.chunk, seq);\n  const int ntiles = s_hi > s_lo ? (s_hi - s_lo + 31) >> 5 : 0;\n  const int* ptr = p.pt + (size_t)b * p.stride_pt;\n  const int mytok"),
    ("    *reinterpret_cast<uint4*>(q16 + pr * 128 + 16 * (tid & 7)) = h;\n  }\n",
     "    *reinterpret_cast<uint4*>(q16 + pr * 128 + 16 * (tid & 7)) = h;\n  }\n  PROF(2);\n"),
    ("    if ((pr >> 2) < L) new_kv8<false>(p, b, pr >> 2, pr & 3, tid & 7, seq, nk, nv, ksc, vsc);\n  }\n",
     "    if ((pr >> 2) < L) new_kv8<false>(p, b, pr >> 2, pr & 3, tid & 7, seq, nk, nv, ksc, vsc);\n  }\n  PROF(3);\n"),
    ("    __syncthreads();  // tile i landed; every warp is done with the f16 tiles and with stage (i-1) % ST\n",
     "    __syncthreads();  // tile i landed; every warp is done with the f16 tiles and with stage (i-1) % ST\n    if (i == 0) PROF(4);\n"),
    ("  cp_wait<0>();\n  if (has_new) {\n    __syncthreads();\n    cvt_tile(smem_u32(nk)",
     "  cp_wait<0>();\n  PROF(5);\n  if (has_new) {\n    __syncthreads();\n    cvt_tile(smem_u32(nk)"),
    ("  finish<128, 256>(p, b, s_id, nsp, fin, flse, vsc, sflag);",
     "  PROF(6);\n  finish<128, 256>(p, b, s_id, nsp, fin, flse, vsc, sflag);"),
    # finish (both kernels)
    ("    epilogue<ND>(p, tk, qh, d0, o, vsc, live);\n    return;\n  }\n  {  // this split's partial",
     "    epilogue<ND>(p, tk, qh, d0, o, vsc, live);\n    PROF(9);\n    return;\n  }\n  {  // this split's partial"),
    ("  if (tid == 0) *sflag = atomicAdd(cb + 1 + grp, 1);\n  __syncthreads();\n",
     "  if (tid == 0) *sflag = atomicAdd(cb + 1 + grp, 1);\n  __syncthreads();\n  PROF(7);\n"),
    ("  if (tid == 0) cb[1 + grp] = 0;\n  if (ngrp == 1) {\n    epilogue<ND>(p, tk, qh, d0, o, vsc, live);\n    return;\n  }\n",
     "  PROF(8);\n  if (tid == 0) cb[1 + grp] = 0;\n  if (ngrp == 1) {\n    epilogue<ND>(p, tk, qh, d0, o, vsc, live);\n    PROF(9);\n    return;\n  }\n"),
    ("  if (tid == 0) *sflag = atomicAdd(cb, 1);\n  __syncthreads();\n",
     "  if (tid == 0) *sflag = atomicAdd(cb, 1);\n  __syncthreads();\n  PROF(10);\n"),
    ("  merge_rows<ND, R>(p.ws2o, p.ws2l, b * p.maxg, ngrp, r, d0, o, lse);\n  if (tid == 0) cb[0] = 0;\n  epilogue<ND>(p, tk, qh, d0, o, vsc, live);\n",
     "  merge_rows<ND, R>(p.ws2o, p.ws2l, b * p.maxg, ngrp, r, d0, o, lse);\n  PROF(11);\n  if (tid == 0) cb[0] = 0;\n  epilogue<ND>(p, tk, qh, d0, o, vsc, live);\n  PROF(12);\n"),
]

_PROF_SET = r'''
void prof_set(at::Tensor buf) {
  unsigned long long* ptr = buf.numel() ? reinterpret_cast<unsigned long long*>(buf.data_ptr()) : nullptr;
  cudaMemcpyToSymbol(c1::g_prof, &ptr, sizeof(ptr));
}
'''


def _prof_source():
    src = _C1_CU
    missing = []
    for a, b in _PROF_SUBS:
        if src.count(a) == 0:
            missing.append(a[:50].replace("\n", " "))
            continue
        src = src.replace(a, b)
    ns = "namespace c1 {"
    assert src.count(ns) >= 1, "no namespace"
    src = src.replace(ns, ns + _PROF_HDR, 1)
    return src + _PROF_SET, missing


_PROF_MOD = {"mod": None}


def _prof_module():
    if _PROF_MOD["mod"] is None:
        import hashlib

        from torch.utils.cpp_extension import load_inline

        src, missing = _prof_source()
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}"
        tag = hashlib.sha1((src + arch).encode()).hexdigest()[:12]
        t0 = time.time()
        _PROF_MOD["mod"] = load_inline(
            name=f"ad_c1prof_{tag}", cpp_sources=[_C1_DECL, "void prof_set(at::Tensor buf);"], cuda_sources=src,
            functions=["c1_launch", "prof_set"], extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
            verbose=False)
        _PROF_MOD["missing"] = missing
        print(f"LAB prof build {time.time() - t0:.1f}s missing_anchors={len(missing)} {missing[:3]}", flush=True)
    return _PROF_MOD["mod"]


def _prof_run(data, cc, flush, reps=7, clk_ghz=1.98):
    """Run C1 config cc eagerly (cold L2) with the instrumented module; per phase: median and max over CTAs of
    the time since the CTA's own start (clock64), plus CTA start skew and kernel span (globaltimer)."""
    mod = _prof_module()
    real = _C1["mod"]
    cfg = data["config"]
    batch, page, window = cfg["batch"], cfg["page_size"], cfg["window"]
    pt = data["page_table"]
    max_tok = pt.shape[1] * page
    span = min(max_tok, window) if window else max_tok
    chunk = -(-max(cc[0], -(-span // MAX_SPLITS)) // 32) * 32
    grid0 = max(1, -(-span // chunk))
    buf = torch.zeros(grid0 * batch * 32, dtype=torch.int64, device=data["qkv"].device)
    rows = []
    try:
        _C1["mod"] = mod
        for r in range(reps):
            buf.zero_()
            mod.prof_set(buf)
            flush.neg_()
            _run_c1(data, cc)
            torch.cuda.synchronize()
            rows.append(buf.view(grid0 * batch, 16, 2).cpu())
    finally:
        _C1["mod"] = real
        mod.prof_set(torch.empty(0, dtype=torch.int64, device=data["qkv"].device))
        torch.cuda.synchronize()
    out = {}
    import statistics as _st
    per = {i: [] for i in range(1, 13)}
    skew, spans = [], []
    for P in rows[2:]:  # drop warm-up
        gt = P[:, :, 0].double()
        ck = P[:, :, 1].double()
        live = gt[:, 0] > 0
        if not bool(live.any()):
            continue
        g0 = gt[live, 0]
        skew.append(float(g0.max() - g0.min()))
        endv = gt[live].max()
        spans.append(float(endv - g0.min()))
        for i in range(1, 13):
            m = live & (gt[:, i] > 0)
            if m.any():
                d = (ck[m, i] - ck[m, 0]) / clk_ghz
                per[i].append((float(d.median()), float(d.max()), int(m.sum())))
    out["skew"] = _st.median(skew) if skew else float("nan")
    out["span"] = _st.median(spans) if spans else float("nan")
    out["ph"] = {i: (_st.median(x[0] for x in v), _st.median(x[1] for x in v), v[0][2]) for i, v in per.items() if v}
    return out


def _lab_prof(budget=60.0):
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device=dev)
    try:
        _prof_module()
    except Exception as e:  # noqa: BLE001
        print(f"LAB prof build failed {type(e).__name__}: {str(e)[-300:]}", flush=True)
        return
    names = {1: "seq", 2: "qn", 3: "sync", 4: "kv0", 5: "loop", 6: "wmrg", 7: "atom", 8: "mrg1", 9: "epi1",
             10: "atom2", 11: "mrg2", 12: "epi2"}
    cases = [(True, 1, 1, (32, 3, 16)), (True, 1, 1, (64, 3, 16)), (True, 1, 1, (128, 2, 16)),
             (True, 1, 1, (128, 2, 4)), (True, 16, 1, (256, 2, 16)), (True, 32, 1, (512, 3, 16)),
             (False, 1, 1, (640, 3, 16)), (True, 1, 8, (128, 3, 16, 2)), (True, 16, 8, (512, 3, 16, 2)),
             (True, 1, 8, (64, 4, 16, 1)), (True, 1, 8, (256, 4, 16, 1)),
             (True, 16, 8, (256, 4, 16, 1)), (False, 16, 8, (5120, 4, 16, 1))]
    cur = None
    for sliding, batch, length, cc in cases:
        if time.time() - t0 > budget:
            print("LAB prof budget stop", flush=True)
            break
        try:
            if cur is None or cur[0] != (sliding, batch, length):
                cur = ((sliding, batch, length), _synth(batch, length, sliding, dev, seed=77))
            data = cur[1]
            ev = _graph_time(lambda: _run_c1(data, cc), flush)
            r = _prof_run(data, cc, flush)
            ph = " ".join(f"{names[i]}={v[0] / 1e3:.2f}/{v[1] / 1e3:.2f}" + (f"x{v[2]}" if i >= 7 else "")
                          for i, v in sorted(r["ph"].items()))
            print(f"LAB prof {'s' if sliding else 'f'}B{batch}L{length} {_fmt(('c1', cc))} ev={ev:.2f} "
                  f"skew={r['skew'] / 1e3:.2f} span={r['span'] / 1e3:.2f} | {ph}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"LAB prof ERR {sliding} B{batch} L{length} {cc}: {type(e).__name__}: {str(e)[:150]}", flush=True)
        torch.cuda.synchronize()
    del cur, flush
    torch.cuda.empty_cache()
    print(f"LAB prof done {time.time() - t0:.1f}s", flush=True)


if LAB and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    try:
        _lab_prof()
    except Exception as _e:  # noqa: BLE001
        print(f"LAB prof failed {type(_e).__name__}: {_e}", flush=True)
    torch.cuda.synchronize()
