"""Round 10 stage B: candidate generator over cand_r10_frozen_e.py (check 5ac71a49 2.1023x).

Change (one new kernel instantiation, no other kernel changed):
  SL decode at batch 1 back on the R4-2 decode code (template switch R42 of sl_kernel):
    * per-tile page-table load right before the tile's cp.async (R4-4 hoisted the loads of a warp's first 3 tiles),
    * ungrouped merge loop (max: plain loop, sum: #pragma unroll 2; R4-3 grouped it by 4 ranks with predicates),
    * no push-merge code compiled (push is a compile-time false).
  Judge history (raw medians, us, same routes sl/n16 and sl/n2/c132 throughout):
    sliding d1: R4-1 10.21, R4-2 10.27 (this code) | R4-3 10.75 (grouped merge) | R4-6..F-e 11.12-11.33 (13 runs)
    full d1:    R4-2 19.92 (this code), R4-3 20.26 (grouped merge) | R4-4.. F-e 21.17-22.43 (hoist + push code)
  The sm_90a SASS of sl_kernel<false, 8, 0, true> is compared with R4-2's sl_kernel<false, 8, 0> (r10b/sl_sass.py).
  Routes: sB1L1 sl/n16 and fB1L1 sl/n2/c132 get push code 2 (= the R42 kernel); everything else unchanged.
usage: python r10b/mk_r10b.py <out.py> [--no-route]   (--no-route: kernel compiled, table unchanged; for labs)
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AD = os.path.dirname(HERE)
BASE = os.path.join(AD, "cand_r10_frozen_e.py")
BASE_MD5 = "ebc0f6f2eebacce8e1e2a306f565bd81"

out_p = sys.argv[1]
no_route = "--no-route" in sys.argv
src = open(BASE).read()
assert hashlib.md5(src.encode()).hexdigest() == BASE_MD5, "base changed"


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:200])
    return s.replace(old, new)


# ---- kernel: template switch R42 (default false = the current code, SASS unchanged)
src = rep(src, '''template <bool VER, int NW, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB) sl_kernel(const Params p) {''',
          '''// R42 (r10b): the R4-2 decode code (checks a653b762 / bc0a28ca: sliding d1 ~0.9 us and full d1 ~1.5 us faster raw
// than the code below on the judge): per-tile page-table loads, ungrouped merge loop, no push code compiled.
template <bool VER, int NW, int MINB, bool R42 = false>
__global__ void __launch_bounds__(NW * 32, MINB) sl_kernel(const Params p) {''')
src = rep(src, "  const bool push = p.push != 0;\n", "  const bool push = !R42 && p.push != 0;\n")

old_kv = '''  // K/V tiles (group 1); rows past the cached keys are zero-filled (the new-token rows are written after the wait).
  // The page-table loads of a warp's first PTW tiles are all issued before any cp.async (one DRAM round trip, not
  // one per tile); tiles past NW * PTW (large CTAs) take the per-tile loop.
  constexpr int PTW = 3;
  const int pmask = (1 << p.page_lg) - 1;
  int pg[PTW];
#pragma unroll
  for (int u = 0; u < PTW; u++) {
    const int k = warp + NW * u, i0 = (t_lo + k) * 32;
    pg[u] = 0;
    if (k < nt && i0 + lane < ncached) pg[u] = __ldg(ptr + ((lo + i0 + lane) >> p.page_lg));
  }
#pragma unroll 1
  for (int u = 0; warp + NW * u < nt; u++) {  // one copy of the issue code (small SASS)
    const int k = warp + NW * u, i0 = (t_lo + k) * 32;
    int pgv = u == 0 ? pg[0] : (u == 1 ? pg[1] : pg[2]);
    if (u >= PTW) pgv = i0 + lane < ncached ? __ldg(ptr + ((lo + i0 + lane) >> p.page_lg)) : 0;
    const int row = (pgv << p.page_lg) + ((lo + i0 + lane) & pmask);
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
  STAMP(2);
'''
new_kv = '''  if constexpr (R42) {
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
  } else {
''' + old_kv.replace('''  asm volatile("cp.async.commit_group;\\n" ::);
  STAMP(2);
''', '''  }
  asm volatile("cp.async.commit_group;\\n" ::);
  STAMP(2);
''')
src = rep(src, old_kv, new_kv)

old_mg = '''    // groups of 4 ranks, unrolled with predicates: 4 independent smem loads in flight (compact code)
    float M = NEG_INF;
#pragma unroll 1
    for (int k0 = 0; k0 < NS; k0 += 4) {
#pragma unroll
      for (int u = 0; u < 4; u++) M = fmaxf(M, k0 + u < NS ? lr[k0 + u] : NEG_INF);
    }
    const float mu = M == NEG_INF ? 0.f : M;
    float den = 0.f;
#pragma unroll 1
    for (int k0 = 0; k0 < NS; k0 += 4) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const int k = k0 + u;
        if (k < NS) {
          const float w = ex2(lr[k] - mu);
          den += w;
          const float4 xa = *reinterpret_cast<const float4*>(sr + k * 64 + 4 * c8);
          const float4 xb = *reinterpret_cast<const float4*>(sr + k * 64 + 32 + 4 * c8);
          o[0] += w * xa.x;
          o[1] += w * xa.y;
          o[2] += w * xa.z;
          o[3] += w * xa.w;
          o[4] += w * xb.x;
          o[5] += w * xb.y;
          o[6] += w * xb.z;
          o[7] += w * xb.w;
        }
      }
    }
'''
new_mg = '''    // groups of 4 ranks, unrolled with predicates: 4 independent smem loads in flight (compact code)
    float M = NEG_INF;
    if constexpr (R42) {
    for (int k = 0; k < NS; k++) M = fmaxf(M, lr[k]);
    } else {
#pragma unroll 1
    for (int k0 = 0; k0 < NS; k0 += 4) {
#pragma unroll
      for (int u = 0; u < 4; u++) M = fmaxf(M, k0 + u < NS ? lr[k0 + u] : NEG_INF);
    }
    }
    const float mu = M == NEG_INF ? 0.f : M;
    float den = 0.f;
    if constexpr (R42) {
#pragma unroll 2
    for (int k = 0; k < NS; k++) {
      const float w = ex2(lr[k] - mu);
      den += w;
      const float4 xa = *reinterpret_cast<const float4*>(sr + k * 64 + 4 * c8);
      const float4 xb = *reinterpret_cast<const float4*>(sr + k * 64 + 32 + 4 * c8);
      o[0] += w * xa.x;
      o[1] += w * xa.y;
      o[2] += w * xa.z;
      o[3] += w * xa.w;
      o[4] += w * xb.x;
      o[5] += w * xb.y;
      o[6] += w * xb.z;
      o[7] += w * xb.w;
    }
    } else {
#pragma unroll 1
    for (int k0 = 0; k0 < NS; k0 += 4) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const int k = k0 + u;
        if (k < NS) {
          const float w = ex2(lr[k] - mu);
          den += w;
          const float4 xa = *reinterpret_cast<const float4*>(sr + k * 64 + 4 * c8);
          const float4 xb = *reinterpret_cast<const float4*>(sr + k * 64 + 32 + 4 * c8);
          o[0] += w * xa.x;
          o[1] += w * xa.y;
          o[2] += w * xa.z;
          o[3] += w * xa.w;
          o[4] += w * xb.x;
          o[5] += w * xb.y;
          o[6] += w * xb.z;
          o[7] += w * xb.w;
        }
      }
    }
    }
'''
src = rep(src, old_mg, new_mg)

# ---- host: the template switch through sl_attr / sl_go / sl_occ, dispatch on push code 2 (decode only)
src = rep(src, '''template <bool VER, int NW, int MB>
static cudaError_t sl_attr(int smem, int ns) {
  static int smem_set = 0;
  static bool np_set = false;
  auto k = sl::sl_kernel<VER, NW, MB>;''', '''template <bool VER, int NW, int MB, bool R42 = false>
static cudaError_t sl_attr(int smem, int ns) {
  static int smem_set = 0;
  static bool np_set = false;
  auto k = sl::sl_kernel<VER, NW, MB, R42>;''')
src = rep(src, '''template <bool VER, int NW, int MB>
static void sl_go(const sl::Params& p, int ns, int B, int smem, cudaStream_t stream) {
  C10_CUDA_CHECK((sl_attr<VER, NW, MB>(smem, ns)));
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = sl_cfg(ns, B, smem, NW, stream, attr);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_kernel<VER, NW, MB>, p));''', '''template <bool VER, int NW, int MB, bool R42 = false>
static void sl_go(const sl::Params& p, int ns, int B, int smem, cudaStream_t stream) {
  C10_CUDA_CHECK((sl_attr<VER, NW, MB, R42>(smem, ns)));
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = sl_cfg(ns, B, smem, NW, stream, attr);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_kernel<VER, NW, MB, R42>, p));''')
src = rep(src, "  p.push = push ? 1 : 0;\n", "  p.push = push == 1 ? 1 : 0;  // 2 = the R42 decode kernel (pull merge)\n")
src = rep(src, '''  if (L == 1 && nw == 3)  // decode, 8 warps, 3 CTAs/SM
    sl_go<false, 8, 3>(p, (int)ns, gy, (int)smem, stream);
  else if (L == 1)''', '''  if (L == 1 && nw == 3)  // decode, 8 warps, 3 CTAs/SM
    sl_go<false, 8, 3>(p, (int)ns, gy, (int)smem, stream);
  else if (L == 1 && push == 2)  // decode on the R4-2 code (r10b)
    sl_go<false, 8, 0, true>(p, (int)ns, gy, (int)smem, stream);
  else if (L == 1)''')

# ---- Python: push code 2 = R42 (pull merge: same geometry as push 0)
src = rep(src, '''    ncl = max(1, int(ncl))
    push = int(bool(push))
    key = (str(dev), length, window, max_tok, ns, pad, nw, ncl, push)''', '''    ncl = max(1, int(ncl))
    var = int(push) if int(push) in (0, 1, 2) else 1  # r10b: 2 = the R42 decode kernel (pull merge, R4-2 code)
    var = 0 if (var == 2 and (length > 1 or nw != 8)) else var
    push = int(var == 1)
    key = (str(dev), length, window, max_tok, ns, pad, nw, ncl, var)''')
src = rep(src, "                gm = (n, smem, qs_off, nw, ncl, push)\n", "                gm = (n, smem, qs_off, nw, ncl, var)\n")

if not no_route:
    src = rep(src, '''_TABLE.update({(True, 16, 8, 16, 2, 1): ('wv9', (8, (64, 6, 2, 1, 0), 't'))})  # r10 stage B: sliding verify B16 on WV9
''', '''_TABLE.update({(True, 16, 8, 16, 2, 1): ('wv9', (8, (64, 6, 2, 1, 0), 't'))})  # r10 stage B: sliding verify B16 on WV9
_TABLE.update({(True, 1, 1, 16, 2, 1): ('sl', (16, 0, 8, 1, 2)), (False, 1, 1, 16, 2, 1): ('sl', (2, 0, 8, 132, 2))})  # r10b: d1 on the R42 kernel
''')

open(out_p, "w").write(src)
print(out_p, hashlib.md5(src.encode()).hexdigest())
