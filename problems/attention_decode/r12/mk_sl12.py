"""r12 SL source transform: decode PIPE mode (per-tile cp.async mbarriers) on top of the base file's _SL_CU.
Every existing kernel instantiation keeps its SASS (PIPE is a new template parameter, default false; the host only
gains a dispatch branch). PIPE (decode, L = 1):
  - thread 0 initializes one mbarrier per CTA tile (count 32 = the issuing warp's cp.async.mbarrier.arrive.noinc) and a
    new-token barrier (count 32 = warp 0's plain arrives) after the page-table loads are issued, then __syncthreads;
  - the issue loop arrives (noinc) on tile k's barrier after the thread's 16 copies of tile k; the new-token row
    (key index ncached, row nval of its tile) gets NO cp.async (no zero-fill) -- warp 0 of the owning CTA stores the
    FP8 bytes there with st.shared and arrives on the new-token barrier (release); rows past it are zero-filled by
    cp.async as before (covered by the tile barrier);
  - after the q RMSNorm / RoPE: __syncthreads (q visible), the new-token store + arrive, then each consumer warp waits on
    tile k's barrier (and the new-token barrier for the owner's tile) right before computing tile k -- compute overlaps the
    remaining loads instead of waiting for all of them (cp.async.wait_group 0 + __syncthreads);
  - the barriers sit after q (and after the push staging + its mbarrier); host smem + 8 * (maxt + 1), 8-aligned.
usage (library): from mk_sl12 import sl12 ; new_cu = sl12(old_cu)"""


def _rep(s, old, new, count=1):
    n = s.count(old)
    assert n == count, (n, old[:120])
    return s.replace(old, new)


def sl12(cu):
    s = cu
    s = _rep(s, "DEVI void cp_async16(uint32_t dst, const void* src, bool valid) {\n",
             "DEVI void cp_async16(uint32_t dst, const void* src, bool valid) {\n"
             "#ifdef SL_SYNC_LOAD  // r12 protocol-check build (racecheck): synchronous copy, no async proxy\n"
             "  uint4 v = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);\n"
             "  asm volatile(\"st.shared.v4.b32 [%0], {%1, %2, %3, %4};\\n\" ::\"r\"(dst), \"r\"(v.x), \"r\"(v.y), \"r\"(v.z), \"r\"(v.w) : \"memory\");\n"
             "  return;\n"
             "#endif\n")
    s = _rep(s, "DEVI void mbar_wait0(uint32_t a) {",
             "DEVI void cp_async_mbar_arrive(uint32_t a) {\n"
             "#ifdef SL_SYNC_LOAD\n"
             "  asm volatile(\"mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\\n\" ::\"r\"(a) : \"memory\");\n"
             "#else\n"
             "  asm volatile(\"cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\\n\" ::\"r\"(a) : \"memory\");\n"
             "#endif\n"
             "}\n"
             "DEVI void mbar_arrive_cta(uint32_t a) {\n"
             "  asm volatile(\"mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\\n\" ::\"r\"(a) : \"memory\");\n"
             "}\n"
             "DEVI void mbar_wait_cta0(uint32_t a) {  // phase 0 of a CTA-local barrier (acquire.cta)\n"
             "  asm volatile(\"{\\n .reg .pred p;\\n WAITC_%=:\\n mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], 0;\\n\"\n"
             "               \" @!p bra WAITC_%=;\\n}\\n\" ::\"r\"(a) : \"memory\");\n"
             "}\n"
             "DEVI void mbar_wait0(uint32_t a) {")
    s = _rep(s, "template <bool VER, int NW, int MINB>\n__global__ void __launch_bounds__(NW * 32, MINB) sl_kernel(const Params p) {\n"
                "  static_assert(NW == 8 || (VER && NW == 16), \"8 warps, or 16 for verify\");\n",
             "template <bool VER, int NW, int MINB, bool PIPE = false>\n__global__ void __launch_bounds__(NW * 32, MINB) sl_kernel(const Params p) {\n"
             "  static_assert(NW == 8 || (VER && NW == 16), \"8 warps, or 16 for verify\");\n"
             "  static_assert(!PIPE || (!VER && NW == 8), \"r12 PIPE: decode, 8 warps\");\n")
    # page-table loads issued -> barrier init (thread 0) + CTA barrier, before the first arrive of the issue loop
    s = _rep(s, "    if (k < nt && i0 + lane < ncached) pg[u] = __ldg(ptr + ((lo + i0 + lane) >> p.page_lg));\n  }\n",
             "    if (k < nt && i0 + lane < ncached) pg[u] = __ldg(ptr + ((lo + i0 + lane) >> p.page_lg));\n  }\n"
             "  // r12 PIPE: tile barriers [nt] + the new-token barrier, after q (and the push staging + its mbarrier)\n"
             "  const uint32_t tbar = sb + (uint32_t)(p.qs_off + R * 128 + (push ? (R + 16) * 65 * 4 + 16 : 0));\n"
             "  const uint32_t ntbar = tbar + 8u * (uint32_t)nt;\n"
             "  if (PIPE) {\n"
             "    if (tid == 0) {\n"
             "      for (int k = 0; k < nt; k++) mbar_init(tbar + 8u * k, 32);\n"
             "      mbar_init(ntbar, 32);\n"
             "    }\n"
             "    __syncthreads();  // initialized before any arrive (the page-table loads are already in flight)\n"
             "  }\n")
    s = _rep(s, "      const bool ok = tk < nval;\n      const size_t src = (size_t)(ok ? r : 0) * 128 + c8 * 16;\n"
                "      cp_async16(sb + k * 8192 + swz(tk, c8), p.kc + src, ok);\n"
                "      cp_async16(sb + k * 8192 + 4096 + swz(tk, c8), p.vc + src, ok);\n    }\n",
             "      const bool ok = tk < nval;\n      const size_t src = (size_t)(ok ? r : 0) * 128 + c8 * 16;\n"
             "      if (!PIPE || tk != nval) {  // PIPE: the new-token row is stored by warp 0 (no zero-fill to race with)\n"
             "        cp_async16(sb + k * 8192 + swz(tk, c8), p.kc + src, ok);\n"
             "        cp_async16(sb + k * 8192 + 4096 + swz(tk, c8), p.vc + src, ok);\n      }\n    }\n"
             "    if (PIPE) cp_async_mbar_arrive(tbar + 8u * k);  // tile k: this thread's copies landed\n")
    s = _rep(s, "  asm volatile(\"cp.async.wait_group 0;\\n\" ::);\n"
                "  __syncthreads();  // cp.async.wait_group is per-thread: all K/V tile writes (incl. zero-fills) must land before the new-token store\n"
                "  if (nown) *reinterpret_cast<uint2*>(sm + nk * 8192 + (is_k ? 0 : 4096) + swz(ni & 31, ncol >> 4) + (ncol & 15)) = nw;\n"
                "  __syncthreads();\n",
             "  if (PIPE) {\n"
             "    __syncthreads();  // q (f16, in place) visible to every warp\n"
             "    if (nown) {  // warp-uniform: warp 0 of the CTA that owns the new token's tile (L = 1)\n"
             "      *reinterpret_cast<uint2*>(sm + nk * 8192 + (is_k ? 0 : 4096) + swz(ni & 31, ncol >> 4) + (ncol & 15)) = nw;\n"
             "      mbar_arrive_cta(ntbar);  // release: the row is in smem (no cp.async writes that row in PIPE mode)\n"
             "    }\n"
             "  } else {\n"
             "  asm volatile(\"cp.async.wait_group 0;\\n\" ::);\n"
             "  __syncthreads();  // cp.async.wait_group is per-thread: all K/V tile writes (incl. zero-fills) must land before the new-token store\n"
             "  if (nown) *reinterpret_cast<uint2*>(sm + nk * 8192 + (is_k ? 0 : 4096) + swz(ni & 31, ncol >> 4) + (ncol & 15)) = nw;\n"
             "  __syncthreads();\n"
             "  }\n")
    s = _rep(s, "    else\n      tile<true>(S, aq, kb, kb + 4096, kh, sc, lane, loA - i0, hiA - i0, loB - i0, hiB - i0);\n",
             "    else {\n"
             "      if (PIPE) {\n"
             "        mbar_wait_cta0(tbar + 8u * k);  // tile k landed (every issuing thread's copies, incl. zero-fills)\n"
             "        if (k == (ncached >> 5) - t_lo) {  // the new token's tile (k in [0, nt): only in its owner CTA)\n"
             "          mbar_wait_cta0(ntbar);\n"
             "        }\n"
             "      }\n"
             "      tile<true>(S, aq, kb, kb + 4096, kh, sc, lane, loA - i0, hiA - i0, loB - i0, hiB - i0);\n"
             "    }\n")
    s = _rep(s, "  __syncthreads();  // tiles are dead from here on\n",
             "  if (PIPE) asm volatile(\"cp.async.wait_group 0;\\n\" ::);  // (all landed: every tile barrier completed)\n"
             "  __syncthreads();  // tiles are dead from here on\n")
    # host: the PIPE instantiation behind bit 1 of `push` (p.push keeps bit 0)
    s = _rep(s, "template <bool VER, int NW, int MB>\nstatic cudaError_t sl_attr(int smem, int ns) {",
             "template <bool VER, int NW, int MB, bool PIPE = false>\nstatic cudaError_t sl_attr(int smem, int ns) {")
    s = _rep(s, "  auto k = sl::sl_kernel<VER, NW, MB>;\n", "  auto k = sl::sl_kernel<VER, NW, MB, PIPE>;\n")
    s = _rep(s, "template <bool VER, int NW, int MB>\nstatic void sl_go(", "template <bool VER, int NW, int MB, bool PIPE = false>\nstatic void sl_go(")
    s = _rep(s, "  C10_CUDA_CHECK((sl_attr<VER, NW, MB>(smem, ns)));\n", "  C10_CUDA_CHECK((sl_attr<VER, NW, MB, PIPE>(smem, ns)));\n")
    s = _rep(s, "  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_kernel<VER, NW, MB>, p));\n",
             "  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_kernel<VER, NW, MB, PIPE>, p));\n")
    s = _rep(s, "  p.push = push ? 1 : 0;\n", "  p.push = (push & 1) ? 1 : 0;\n  const bool pipe = ((push >> 1) & 1) != 0;  // r12 PIPE (decode, 8 warps)\n")
    s = _rep(s, "  if (L == 1 && nw == 3)  // decode, 8 warps, 3 CTAs/SM\n",
             "  if (L == 1 && pipe)  // r12: decode PIPE (per-tile barriers)\n"
             "    sl_go<false, 8, 0, true>(p, (int)ns, gy, (int)smem, stream);\n"
             "  else if (L == 1 && nw == 3)  // decode, 8 warps, 3 CTAs/SM\n")
    return s


if __name__ == "__main__":
    import sys
    src = open(sys.argv[1]).read()
    i = src.index('_SL_CU = r"""') + len('_SL_CU = r"""')
    j = src.index('"""', i)
    open(sys.argv[2], "w").write(sl12(src[i:j]))
    print("ok")
