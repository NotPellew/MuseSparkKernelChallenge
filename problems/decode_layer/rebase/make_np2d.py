"""Generate cand_vj_np2d.py = cand_vj_np2c.py (read only, md5-checked) + F2: boundary2 folded into the unpooler sk2
epilogue at T <= 32 (fusion round, ROOFLINE_np2b.md §3: removing _boundary2 is worth up to +3.35 %, MEASURED 0253).

F2 (tag "NotPellew np2d F2"):
  * sk2_kernel gets a FUSE2 template flag and a B2Args argument. With FUSE2 every CTA, after storing its unpooler
    rows (bf16, unchanged), accumulates the four per-token sums _boundary2 needs, folded with the identity
    sum(s2^2) = SA + 2 r1 SB + r1^2 SC (vjeux's gluev2 uses the same four sums):
      SD = sum fg^2, SB = sum a b s1 fg, SC = sum b^2 fg^2 over its unpooler rows (fg = f (1 + g_postffn), f = the
      stored bf16 value, as _boundary2 reads it), SA = sum (a s1)^2 over its share of the 8192 columns;
    adds them into a per-call [T, 4] buffer (one global atomic per token and sum), meets the other CTAs at one grid
    barrier (cooperative launch: all 128 CTAs resident, else the launch fails and prepare's self-check turns F2
    off), then applies _boundary2 to its 8192 / 128 = 64 columns for every token: s2 = a s1 + b fg r1 (FP32 out) and
    out = bf16(s2 r2 (1 + g_next)), r1 = rsqrt(SD / 8192 + 1e-8), r2 = rsqrt(sum(s2^2) / 8192 + 1e-5).
    The per-CTA sums live in the ring past the reduction buffer (no static shared memory in other instantiations).
  * Configs: T <= 8 slice8_r192 (1024 rows, 128 CTAs), T 9..32 unpooler32_r144 (8192 rows, 64 per CTA, 128 CTAs;
    T 9..16 uses it at TOKR 16 instead of unpooler16h_r100's 256 CTAs, same packed weights as T 32).
  * The [T, 4] sums and the barrier counter are allocated per call and zeroed by _boundary1 of the SAME call (after
    its PDL wait); the fused kernel reads them only after its own wait, and every kernel between them waits before
    it triggers its dependents: no state crosses calls.
  * Used when the unpooler pick is bf16_proj (T 1, 8, 16, 32 and their buckets) and prepare's self-check passed
    (fused vs the separate unpooler + _boundary2 at T 1, 3, 8, 12, 16, 24, 32; any exception or mismatch: F2 off).
Extension names np2c_ -> np2d_.
usage: python3 problems/decode_layer/rebase/make_np2d.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "cand_vj_np2c.py"
OUT = HERE / "cand_vj_np2d.py"
NP2C_MD5 = "ef265935566ed8d2a51754311754e448"

s = SRC.read_text()
if hashlib.md5(s.encode()).hexdigest() != NP2C_MD5:
    sys.exit("cand_vj_np2c.py is not the np2c this generator was written for")


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:110]!r}")
    s = s.replace(old, new)


# ------------------------------------------------------------------ header
sub("# Changes by team NotPellew (cand_vj_np2c = cand_vj_np2b + read-only WAR proxy fences, rebase/make_np2c.py; np2b =\n",
    "# Changes by team NotPellew (cand_vj_np2d = cand_vj_np2c + F2 boundary2 in the unpooler epilogue, rebase/make_np2d.py;\n"
    "# np2c = np2b + read-only WAR proxy fences, rebase/make_np2c.py; np2b =\n")

# ------------------------------------------------------------------ CUDA: B2Args + gate helper (top of the sk2 source)
sub('bfp_SK2_SRC = r"""\n// NotPellew np2c: for the read-only sk2 sites (R7..R10)\n',
    '''bfp_SK2_SRC = r"""
// NotPellew np2d F2: _boundary2 folded into the unpooler epilogue (FUSE2 instantiations only)
struct B2Args {
  const float* s1;                // [M, 8192] residual stream after boundary 1 (FP32)
  const __nv_bfloat16* gate2;     // [8192] residual gate weight (alpha, beta as _gate_ab)
  const __nv_bfloat16* gpost;     // [8192] post-FFN norm weight - 1 (null: none)
  const __nv_bfloat16* gnext;     // [8192] next layer's norm weight - 1
  float* sums;                    // [M, 4] SA, SB, SC, SD (zeroed earlier in the call by _boundary1)
  int* cnt;                       // grid barrier counter (zeroed by _boundary1)
  float* sout;                    // [M, 8192] s2 (FP32)
  __nv_bfloat16* hout;            // [M, 8192] next layer's input (BF16)
  int ec;                         // epilogue columns per CTA (8192 / grid)
};
__device__ __forceinline__ void np2d_gate_ab(__nv_bfloat16 g, float& al, float& be) {   // as _gate_ab
  const float w = __bfloat162float(g) / 0.3f;
  be = 1.f / (1.f + __expf(-w));
  al = sqrtf(fmaxf((1.f / (1.f + __expf(w))) * (1.f + be), 1e-3f));
}
// NotPellew np2c: for the read-only sk2 sites (R7..R10)
''')
# kernel template + signature
sub('''template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK, bool FUSE>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(''', '''template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK, bool FUSE, bool FUSE2 = false>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(''')
sub('''           float* __restrict__ part, int* __restrict__ rcnt, int pdl) {
#if __CUDA_ARCH__ >= 900
  const int dgv = SK2_DIAG ? dg : 0;''', '''           float* __restrict__ part, int* __restrict__ rcnt, int pdl, B2Args b2) {
#if __CUDA_ARCH__ >= 900
  const int dgv = SK2_DIAG ? dg : 0;''')
# F2 epilogue, after the unchanged store loop
sub('''      *reinterpret_cast<uint2*>(o) = pk;
    }
  }
  if (trace && tid == 0) tr[15] = gtime();
  if ((dgv & 32) && dbg != nullptr && tid == 0) {   // every CTA: SM id, start and end time''', '''      *reinterpret_cast<uint2*>(o) = pk;
    }
  }
  if constexpr (FUSE2) {   // NotPellew np2d F2: _boundary2 in the epilogue (per-column constants once, warp-segmented sums,
                           // one grid barrier, then this CTA's columns for every token; no state survives the call)
    named_bar(1, NC);   // this CTA's BF16 rows are stored (read back below)
    const int ec = b2.ec, e0 = cta * ec, r0 = cta * R, ln = tid & 31;
    float* cal = red + WSK * TOKS * RP;   // ring space past the reduction buffer: [R + ec] alpha, beta, 1 + gpost, 1 + gnext
    float* cbe = cal + 128;
    float* cgp = cbe + 128;
    float* cgn = cgp + 128;
    float* acc = cgn + 128;               // [32 tokens][SA, SB, SC, SD] of this CTA
    float* rr = acc + 128;                // [32 tokens][r1, r2]
    for (int i = tid; i < R + ec; i += NC) {   // columns 0..R-1: this CTA's unpooler rows; R..R+ec-1: its epilogue columns
      const int c = i < R ? r0 + i : e0 + (i - R);
      float al, be;
      np2d_gate_ab(b2.gate2[c], al, be);
      cal[i] = al;
      cbe[i] = be;
      cgp[i] = b2.gpost ? 1.f + __bfloat162float(b2.gpost[c]) : 1.f;
      cgn[i] = 1.f + __bfloat162float(b2.gnext[c]);
    }
    for (int i = tid; i < 4 * 32; i += NC) acc[i] = 0.f;
    named_bar(1, NC);
    const __nv_bfloat16* fo = reinterpret_cast<const __nv_bfloat16*>(out);
    {   // SB, SC, SD over this CTA's unpooler rows: idx = token * R + row, min(R, 32) consecutive lanes share a token
      constexpr int SEG = R < 32 ? R : 32;
      const int tot = (M * R + 31) / 32 * 32;   // whole warps (every lane takes part in the shuffles)
      for (int idx = tid; idx < tot; idx += NC) {
        const int tt = idx / R, r = idx - tt * R;
        float sb = 0.f, sc = 0.f, sd = 0.f;
        if (tt < M) {
          const float fg = __bfloat162float(fo[(size_t)tt * N + r0 + r]) * cgp[r];
          sb = cal[r] * cbe[r] * b2.s1[(size_t)tt * 8192 + r0 + r] * fg;
          sc = cbe[r] * cbe[r] * fg * fg;
          sd = fg * fg;
        }
#pragma unroll
        for (int o = SEG / 2; o > 0; o >>= 1) {
          sb += __shfl_xor_sync(0xffffffffu, sb, o);
          sc += __shfl_xor_sync(0xffffffffu, sc, o);
          sd += __shfl_xor_sync(0xffffffffu, sd, o);
        }
        if ((ln % SEG) == 0 && tt < M) {
          atomicAdd(&acc[tt * 4 + 1], sb);
          atomicAdd(&acc[tt * 4 + 2], sc);
          atomicAdd(&acc[tt * 4 + 3], sd);
        }
      }
    }
    {   // SA over this CTA's share of the 8192 columns (ec is a multiple of 32: a warp's lanes share a token)
      const int tot = (M * ec + 31) / 32 * 32;
      for (int idx = tid; idx < tot; idx += NC) {
        const int tt = idx / ec, c = idx - tt * ec;
        float sa = 0.f;
        if (tt < M) {
          const float a = cal[R + c] * b2.s1[(size_t)tt * 8192 + e0 + c];
          sa = a * a;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sa += __shfl_xor_sync(0xffffffffu, sa, o);
        if (ln == 0 && tt < M) atomicAdd(&acc[tt * 4], sa);
      }
    }
    named_bar(1, NC);
    for (int i = tid; i < M * 4; i += NC) atomicAdd(b2.sums + i, acc[i]);
    named_bar(1, NC);
    if (tid == 0) {   // every CTA is resident (cooperative launch); the counter was zeroed earlier in this call
      __threadfence();   // this CTA's output rows and sums before its arrival
      atomicAdd(b2.cnt, 1);
      int seen;
      while (true) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(seen) : "l"(b2.cnt) : "memory");
        if (seen >= (int)gridDim.x) break;
        __nanosleep(32);
      }
    }
    named_bar(1, NC);
    for (int t = tid; t < M; t += NC) {
      const float sa = __ldcg(b2.sums + 4 * t), sb = __ldcg(b2.sums + 4 * t + 1);
      const float sc = __ldcg(b2.sums + 4 * t + 2), sd = __ldcg(b2.sums + 4 * t + 3);
      const float r1 = rsqrtf(sd / 8192.f + 1e-8f);
      rr[2 * t] = r1;
      rr[2 * t + 1] = rsqrtf((sa + 2.f * r1 * sb + r1 * r1 * sc) / 8192.f + 1e-5f);
    }
    named_bar(1, NC);
    for (int idx = tid; idx < M * ec; idx += NC) {
      const int tt = idx / ec, c = idx - tt * ec, col = e0 + c;
      const float f = col < N ? __bfloat162float(__ldcg(fo + (size_t)tt * N + col)) : 0.f;
      const float s2 = cal[R + c] * b2.s1[(size_t)tt * 8192 + col] + cbe[R + c] * f * cgp[R + c] * rr[2 * tt];
      b2.sout[(size_t)tt * 8192 + col] = s2;
      b2.hout[(size_t)tt * 8192 + col] = __float2bfloat16_rn(s2 * rr[2 * tt + 1] * cgn[R + c]);
    }
  }
  if (trace && tid == 0) tr[15] = gtime();
  if ((dgv & 32) && dbg != nullptr && tid == 0) {   // every CTA: SM id, start and end time''')
# launcher
sub('''template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool FUSE = false>
static void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,
                       int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg,
                       const uint8_t* wsr = nullptr, float* outr = nullptr, float* part = nullptr, int* rcnt = nullptr) {''',
    '''template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool FUSE = false, bool FUSE2 = false>
static void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,
                       int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg,
                       const uint8_t* wsr = nullptr, float* outr = nullptr, float* part = nullptr, int* rcnt = nullptr,
                       B2Args b2 = B2Args{}) {''')
sub("    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK, FUSE>;\n",
    "    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK, FUSE, FUSE2>;\n"
    "    if constexpr (FUSE2) {   // NotPellew np2d F2: epilogue columns per CTA\n"
    "      const int grid = N / R * CL;\n"
    "      TORCH_CHECK(CL == 1 && grid > 0 && 8192 % grid == 0 && (8192 / grid) % 32 == 0 && R + 8192 / grid <= 128 && M <= 32, \"sk2b: grid, columns or M out of range\");\n"
    "      b2.ec = 8192 / grid;\n"
    "    }\n")
sub('''    if (CL > 1 || pdl > 0) {
      cudaLaunchConfig_t lc = {};''', '''    if (CL > 1 || pdl > 0 || FUSE2) {
      cudaLaunchConfig_t lc = {};''')
sub('''      cudaLaunchAttribute at_[2];
      int na = 0;''', '''      cudaLaunchAttribute at_[3];
      int na = 0;
      if (FUSE2) {   // NotPellew np2d F2: the epilogue's grid barrier needs every CTA resident
        at_[na].id = cudaLaunchAttributeCooperative;
        at_[na].val.cooperative = 1;
        ++na;
      }''')
sub('''      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg,
                                        wsr, outr, part, rcnt, pdl));''', '''      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg,
                                        wsr, outr, part, rcnt, pdl, b2));''')
sub('''                                                                               wsr, outr, part, rcnt, 0);''',
    '''                                                                               wsr, outr, part, rcnt, 0, b2);''')
# entry point
sub('''void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {''',
    '''void sk2b(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4, int64_t M,
          int64_t N, int64_t K, int64_t cfg, int64_t tokr, at::Tensor s1, at::Tensor gate2, at::Tensor gpost,
          at::Tensor gnext, at::Tensor sums, at::Tensor cnt, at::Tensor sout, at::Tensor hout) {   // NotPellew np2d F2
  B2Args b2;
  b2.s1 = s1.data_ptr<float>();
  b2.gate2 = reinterpret_cast<const __nv_bfloat16*>(gate2.data_ptr());
  b2.gpost = gpost.numel() ? reinterpret_cast<const __nv_bfloat16*>(gpost.data_ptr()) : nullptr;
  b2.gnext = reinterpret_cast<const __nv_bfloat16*>(gnext.data_ptr());
  b2.sums = sums.data_ptr<float>();
  b2.cnt = cnt.data_ptr<int>();
  b2.sout = sout.data_ptr<float>();
  b2.hout = reinterpret_cast<__nv_bfloat16*>(hout.data_ptr());
  b2.ec = 0;
  @@SK2B_DISPATCH@@
  TORCH_CHECK(false, "sk2b: no config");
}

void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {''')
sub('''void sk2_set_pdl(int64_t n);
"""
''', '''void sk2_set_pdl(int64_t n);
void sk2b(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4, int64_t M,
          int64_t N, int64_t K, int64_t cfg, int64_t tokr, torch::Tensor s1, torch::Tensor gate2, torch::Tensor gpost,
          torch::Tensor gnext, torch::Tensor sums, torch::Tensor cnt, torch::Tensor sout, torch::Tensor hout);
"""
''')
sub('            functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl"],\n',
    '            functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl", "sk2b"],   # NotPellew np2d F2: sk2b\n')
sub('''                'void sk2_set_pdl(int64_t) {}')''', '''                'void sk2_set_pdl(int64_t) {}\\n'
                'void sk2b(at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, '
                'int64_t, int64_t, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, '
                'at::Tensor) { TORCH_CHECK(false, "sk2b needs sm_90"); }')''')
sub('''    return (bfp_SK2_SRC.replace("@@SK2_DISPATCH@@", "\\n  ".join(lines))
            .replace("@@SK2F_DISPATCH@@", "\\n  ".join(flines)))''', '''    blines = []   # NotPellew np2d F2: the fused unpooler + boundary2 instantiations
    for ci, cfg in enumerate(bfp_SK2_CONFIGS):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        for tokr in NP2D_F2_CFG.get(name, ()):
            hl, nstage = bfp__sk2_geom(cfg, tokr)
            mt = 2 if tokr == 32 else 1
            nacc = 1 if (mt == 2 and not hl and nstage >= 4 and NT == 4) else NACC
            blines.append(f"if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, "
                          f"true, false, {nacc}, {CL}, __nv_bfloat16, false, true>(Ws, x, out, ptab, pmax, base4, M, N, K, 0, "
                          f"nullptr, nullptr, nullptr, nullptr, nullptr, b2); return; }}")
    return (bfp_SK2_SRC.replace("@@SK2_DISPATCH@@", "\\n  ".join(lines))
            .replace("@@SK2F_DISPATCH@@", "\\n  ".join(flines))
            .replace("@@SK2B_DISPATCH@@", "\\n  ".join(blines)))''')

# ------------------------------------------------------------------ Python: configs, launcher, boundary1 zeroing, wiring
sub('''bfp_SK2_ROT = False
''', '''bfp_SK2_ROT = False
# NotPellew np2d F2: unpooler configs with 128 CTAs (cooperative, one grid barrier) for the fused unpooler + boundary2
NP2D_F2 = True
NP2D_F2_CFG = {"slice8_r192": (8,), "unpooler32_r144": (16, 32)}
''')
sub('''def bfp_fused_pooler_router(x, state):''', '''def bfp_fused_unpooler_b2(m, state, s1, gate2, gpost, gnext, sums, cnt):
    """NotPellew np2d F2: the unpooler (bf16_proj sk2, m <= 32) with _boundary2 in its epilogue. m [T, 4096] bf16 ->
    (s2 [T, 8192] fp32, out [T, 8192] bf16); sums [T, 4] fp32 and cnt [1] int32 zeroed earlier in the call."""
    T = m.shape[0]
    name = "slice8_r192" if T <= 8 else "unpooler32_r144"
    ci, stream, tab, pmax, b4, n_rows = state["sk2"][name]
    N = 1024 if T <= 8 else 8192
    f = torch.empty((T, N), dtype=torch.bfloat16, device=m.device)
    s2 = torch.empty((T, 8192), dtype=torch.float32, device=m.device)
    out = torch.empty((T, 8192), dtype=torch.bfloat16, device=m.device)
    ext = bfp__get_ext()
    ext.sk2_set_pdl(bfp_SK2_PDL)
    ext.sk2b(stream, m, f, tab, pmax, b4, T, N, 4096, ci, bfp__sk2_tokr(T), s1, gate2, gpost, gnext, sums, cnt, s2, out)
    return s2, out


def bfp_fused_pooler_router(x, state):''')
# _boundary1 zeroes the F2 sums / counter of this call
sub('''def _boundary1(P, S: tl.constexpr, T, STREAM, A1, B1, G, S1OUT, HOUT, USE_PDL: tl.constexpr = False):''',
    '''def _boundary1(P, S: tl.constexpr, T, STREAM, A1, B1, G, S1OUT, HOUT, USE_PDL: tl.constexpr = False,
               B2S=None, B2C=None, ZB2: tl.constexpr = False):''')
sub('''        tl.extra.cuda.gdc_wait()   # P (the o-projection) is the producer's output
    a = tl.zeros([8192], dtype=tl.float32)''', '''        tl.extra.cuda.gdc_wait()   # P (the o-projection) is the producer's output
    if ZB2:   # NotPellew np2d F2: this call's boundary2 sums and barrier counter (read by the fused unpooler, later)
        tl.store(B2S + t * 4 + tl.arange(0, 4), tl.zeros([4], dtype=tl.float32))
        if t == 0:
            tl.store(B2C + tl.arange(0, 1), tl.zeros([1], dtype=tl.int32))
    a = tl.zeros([8192], dtype=tl.float32)''')
sub('''    s1 = torch.empty((T, HIDDEN), **f32)
    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if v2:''', '''    s1 = torch.empty((T, HIDDEN), **f32)
    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    f2 = _np2d_f2_use(state, T) and not v2   # NotPellew np2d F2: the unpooler + boundary2 in one kernel
    b2s = torch.empty((T, 4), **f32) if f2 else None
    b2c = torch.empty((1,), device=dev, dtype=torch.int32) if f2 else None
    if v2:''')
sub('''        _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''', '''        _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T), B2S=b2s, B2C=b2c, ZB2=f2)''')
sub('''    # 6. unpooler + post-FFN boundary + next layer's norm
    wu = state["unpool_slice"] if T <= 8 else state["unpool"]''', '''    # 6. unpooler + post-FFN boundary + next layer's norm
    if f2:   # NotPellew np2d F2: one launch, _boundary2 in the unpooler's epilogue
        _bfp_pdl(T)
        s2, out = bfp_fused_unpooler_b2(m, state["bfp"], s1, state["gate2"], state["g_postffn"], state["g_next"], b2s, b2c)
        return out, s2, ids
    wu = state["unpool_slice"] if T <= 8 else state["unpool"]''')
# use rule + prepare self-check
sub('''def _after_attention(data, state, o_in, gate, T):''', '''def _np2d_f2_use(state, T):
    """NotPellew np2d F2 applies where the unpooler runs bf16_proj (as dense() would pick it) and prepare's check passed."""
    if not NP2D_F2 or T > BFP_MAX_T or state.get("bfp") is None or not state.get("np2d_f2_ok"):
        return False
    mmp_ = state.get("mm_pick", {})
    return mmp_.get((T, "un"), mmp_.get((_bucket(T), "un"), False)) == "bfp"


def _np2d_f2_check(st):
    """NotPellew np2d F2: the fused kernel against the separate unpooler + _boundary2 on random inputs at T 1, 3, 8,
    12, 16, 24, 32 (both paths use this state's own weights); off on any exception or mismatch."""
    st["np2d_f2_ok"] = False
    if not NP2D_F2 or st.get("bfp") is None:
        return
    dev = st["gate2"].device
    g = torch.Generator(device=dev).manual_seed(4721)
    worst = 0.0
    try:
        for T in (1, 3, 8, 12, 16, 24, 32):
            m = (torch.randn((T, D_EXPERT), generator=g, device=dev) * 0.05).to(torch.bfloat16)
            s1 = torch.randn((T, HIDDEN), generator=g, device=dev) * 3.0
            _bfp_pdl(T)
            wu = st["unpool_slice"] if T <= 8 else st["unpool"]
            P = _bfp_gemm(st, "un", m, T, wu.shape[0], D_EXPERT).view(1, T, wu.shape[0])
            s2r = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
            outr = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
            _boundary2[(T,)](P, 1, T, wu.shape[0], s1, st["gate2"], st["gate2"], st["g_postffn"], st["g_next"], s2r, outr,
                             num_warps=16)
            sums = torch.zeros((T, 4), device=dev, dtype=torch.float32)
            cnt = torch.zeros((1,), device=dev, dtype=torch.int32)
            s2f, outf = bfp_fused_unpooler_b2(m, st["bfp"], s1, st["gate2"], st["g_postffn"], st["g_next"], sums, cnt)
            torch.cuda.synchronize()
            e1 = float((s2f - s2r).norm() / s2r.norm())
            e2 = float((outf.float() - outr.float()).norm() / outr.float().norm())
            worst = max(worst, e1, e2)
            if not (e1 < 1e-3 and e2 < 2e-2):   # (T 9..16: the separate path's unpooler is another sk2 config)
                print(f"[np2d] F2 check T={T}: rel s2 {e1:.2e}, out {e2:.2e}: F2 off", flush=True)
                return
        st["np2d_f2_ok"] = True
        _np_warm(st)   # the post-attention path with F2 on (Triton specializations, lazily allocated buffers)
    except Exception as ex:  # noqa: BLE001
        st["np2d_f2_ok"] = False
        print("[np2d] F2 check failed, F2 off:", repr(ex)[:200], flush=True)
        return
    finally:
        _bfp_pdl(1)
    print(f"[np2d] F2 on (fused unpooler + boundary2, T <= 32), worst rel {worst:.1e}", flush=True)


def _after_attention(data, state, o_in, gate, T):''')
sub('''    _np2_v18_prepare(weights, st, _np_t0)   # NotPellew np2 N3 (deadline-admitted; np1 behaviour if skipped / failed)
''', '''    _np2d_f2_check(st)   # NotPellew np2d F2 (before v18's warm-up re-runs the post-attention path)
    _np2_v18_prepare(weights, st, _np_t0)   # NotPellew np2 N3 (deadline-admitted; np1 behaviour if skipped / failed)
''')
sub('name=f"np2c_', 'name=f"np2d_', 3)
OUT.write_text(s)
print(f"wrote {OUT} {len(s.encode())} bytes md5 {hashlib.md5(s.encode()).hexdigest()}")
