"""Round 4b: SL with PDL in the layer chain ("sl_pdl" plan key). The SL kernel's KV-cache tile loads depend only on
inputs (page table, seq_lens, the cache rows below seq), not on the qkv GEMM before it, so with programmatic
dependent launch they are issued BEFORE griddepcontrol.wait and overlap the qkv GEMM's tail / the launch; everything
that reads the qkv output (q rows, new k/v rows, gate rows) is issued AFTER the wait through ordered loads
(cp.async / asm volatile ld.global.cg), so nvcc cannot hoist them above it. The new-token cache rows are written
after the wait (no predecessor touches the cache). Without PDL (sl_pdl 0) the kernel runs the original order.
usage: python patch_slpdl.py <in.py> <out.py>
"""
import sys

inp, outp = sys.argv[1:3]
s = open(inp).read()


def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old[:140])
    s = s.replace(old, new)


# --- kernel
rep('''  float sm_log2, eps;
  unsigned long long* prof;''', '''  float sm_log2, eps;
  int pdl;                   // 1: PDL launch, KV tiles issued before griddepcontrol.wait, qkv read after it
  unsigned long long* prof;''')

rep('''  const uint32_t sb = smem_u32(sm), qsb = sb + p.qs_off;
  // raw bf16 q rows (row j * 16 + h, 128 B) -> qs by cp.async (group 0); thread (row, chunk c8) of each pass
  constexpr int NQ = VER ? R * 8 / NT : 1;
#pragma unroll
  for (int k = 0; k < NQ; k++) {''', '''  const uint32_t sb = smem_u32(sm), qsb = sb + p.qs_off;
  // ---- key range: indices i in [0, ntot) are positions lo + i; [0, ncached) from the cache, then the L new ones
  const int lo = max(seq - (p.window - 1), 0);
  const int ncached = seq - lo;
  const int ntot = ncached + L;
  const int ntile = (ntot + 31) >> 5;
  const int t_lo = (s * ntile) >> lgns, nt = (((s + 1) * ntile) >> lgns) - t_lo;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  // K/V tiles; rows past the cached keys are zero-filled (the new-token rows are written after the wait). Inputs
  // only (page table, cache rows below seq): with PDL they go out before griddepcontrol.wait.
  auto issue_kv = [&]() {
    for (int k = warp; k < nt; k += NW) {
      const int i0 = (t_lo + k) * 32;
      int row = 0;
      if (i0 + lane < ncached) {
        const int tok = lo + i0 + lane;
        row = (__ldg(ptr + (tok >> p.page_lg)) << p.page_lg) + (tok & ((1 << p.page_lg) - 1));
      }
      const int nval = ncached - i0;
#pragma unroll
      for (int jj = 0; jj < 8; jj++) {
        const int tk = 4 * jj + (lane >> 3);
        const int r = __shfl_sync(0xffffffffu, row, tk);
        const bool ok = tk < nval;
        const size_t src = (size_t)(ok ? r : 0) * 128 + c8 * 16;
        cp_async16(sb + k * 8192 + swz(tk, c8), p.kc + src, ok);
        cp_async16(sb + k * 8192 + 4096 + swz(tk, c8), p.vc + src, ok);
      }
    }
    asm volatile("cp.async.commit_group;\\n" ::);
  };
  if (p.pdl) {
    issue_kv();  // group 0 = K/V
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  // raw bf16 q rows (row j * 16 + h, 128 B) -> qs by cp.async (group 0, or group 1 under PDL); thread (row, chunk c8)
  constexpr int NQ = VER ? R * 8 / NT : 1;
#pragma unroll
  for (int k = 0; k < NQ; k++) {''')

rep('''  if (nj < L) {
    nraw = *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + nj) * p.stride_tok + 16 * 64 +
                                           (which >> 1) * 128 + (which & 1) * 64 + 8 * c8);
    nloc = p.loc[b * L + nj];
  }''', '''  if (nj < L) {
    const void* np_ = p.qkv + (size_t)(b * L + nj) * p.stride_tok + 16 * 64 + (which >> 1) * 128 + (which & 1) * 64 + 8 * c8;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(nraw.x), "=r"(nraw.y), "=r"(nraw.z), "=r"(nraw.w)
                 : "l"(np_) : "memory");  // the qkv GEMM's output: ordered after griddepcontrol.wait
    nloc = p.loc[b * L + nj];
  }''')

rep('''    graw0 = *reinterpret_cast<const uint2*>(gp);
    graw1 = *reinterpret_cast<const uint2*>(gp + 32);''', '''    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(graw0.x), "=r"(graw0.y) : "l"(gp) : "memory");
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(graw1.x), "=r"(graw1.y) : "l"(gp + 32) : "memory");''')

rep('''  // ---- key range: indices i in [0, ntot) are positions lo + i; [0, ncached) from the cache, then the L new ones
  const int lo = max(seq - (p.window - 1), 0);
  const int ncached = seq - lo;
  const int ntot = ncached + L;
  const int ntile = (ntot + 31) >> 5;
  const int t_lo = (s * ntile) >> lgns, nt = (((s + 1) * ntile) >> lgns) - t_lo;
  STAMP(1);
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  // K/V tiles (group 1); rows past the cached keys are zero-filled (the new-token rows are written after the wait)
  for (int k = warp; k < nt; k += NW) {
    const int i0 = (t_lo + k) * 32;
    int row = 0;
    if (i0 + lane < ncached) {
      const int tok = lo + i0 + lane;
      row = (__ldg(ptr + (tok >> p.page_lg)) << p.page_lg) + (tok & ((1 << p.page_lg) - 1));
    }
    const int nval = ncached - i0;
#pragma unroll
    for (int jj = 0; jj < 8; jj++) {
      const int tk = 4 * jj + (lane >> 3);
      const int r = __shfl_sync(0xffffffffu, row, tk);
      const bool ok = tk < nval;
      const size_t src = (size_t)(ok ? r : 0) * 128 + c8 * 16;
      cp_async16(sb + k * 8192 + swz(tk, c8), p.kc + src, ok);
      cp_async16(sb + k * 8192 + 4096 + swz(tk, c8), p.vc + src, ok);
    }
  }
  asm volatile("cp.async.commit_group;\\n" ::);
  STAMP(2);''', '''  STAMP(1);
  if (!p.pdl) issue_kv();  // group 1 = K/V
  STAMP(2);''')

rep('''  // ---- q: RMSNorm, RoPE -> f16, in place (each thread rewrites the 16 bytes it copied)
  asm volatile("cp.async.wait_group 1;\\n" ::);''', '''  // ---- q: RMSNorm, RoPE -> f16, in place (each thread rewrites the 16 bytes it copied)
  if (p.pdl)
    asm volatile("cp.async.wait_group 0;\\n" ::);  // q is the newest group under PDL (K/V went out first)
  else
    asm volatile("cp.async.wait_group 1;\\n" ::);''')

# --- host: PDL launch attribute
rep('''static cudaLaunchConfig_t sl_cfg(int ns, int B, int smem, int nw, cudaStream_t stream, cudaLaunchAttribute* attr) {''',
    '''static cudaLaunchConfig_t sl_cfg(int ns, int B, int smem, int nw, cudaStream_t stream, cudaLaunchAttribute* attr,
                                 int pdl = 0) {''')
rep('''  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cfg;
}''', '''  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (pdl) {
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.numAttrs = 2;
  }
  return cfg;
}''')
rep('''  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = sl_cfg(ns, B, smem, NW, stream, attr);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_kernel<VER, NW>, p));''', '''  cudaLaunchAttribute attr[2];
  cudaLaunchConfig_t cfg = sl_cfg(ns, B, smem, NW, stream, attr, p.pdl);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_kernel<VER, NW>, p));''')
rep('''               int64_t qs_off, double sm_log2, double eps, int64_t nw) {
  sl::Params p;''', '''               int64_t qs_off, double sm_log2, double eps, int64_t nw, int64_t pdl) {
  sl::Params p;
  p.pdl = (int)pdl;''')
rep('''"int64_t qs_off, double sm_log2, double eps, int64_t nw);\\n"''',
    '''"int64_t qs_off, double sm_log2, double eps, int64_t nw, int64_t pdl);\\n"''')

# --- python
rep('''                          cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, nw)
    return out''', '''                          cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, nw, int(pdl))
    return out''')
rep('''def _run_sl(data, qkv3, sc, state):''', '''def _run_sl(data, qkv3, sc, state, pdl=False):''')
rep('''        if attn_c[0] == "sl":
            attn = _run_sl(data, qkv3, attn_c[1], state).view(T, Q_SIZE)''',
    '''        if attn_c[0] == "sl":
            attn = _run_sl(data, qkv3, attn_c[1], state, pdl and bool(plan.get("sl_pdl", 0))).view(T, Q_SIZE)''')
rep('''cb={''.join(str(int(v)) for v in (p.get('cbnd') or (0, 0, 0)))} sl={p.get('sl', 0)}")''',
    '''cb={''.join(str(int(v)) for v in (p.get('cbnd') or (0, 0, 0)))} sl={p.get('sl', 0)}{'p' if p.get('sl_pdl', 0) else ''}")''')
open(outp, "w").write(s)
print("ok", outp)
