"""LAB (timing proxy only, wrong outputs by design): OP3 stream-K throughput test for the qkv projection's sk2 at
T <= 32. With NP_QKSK=<n> (env) the qkv sk2 launch runs n CTAs (one per SM: n = 132) instead of N / R = 96, each over a
contiguous range of the U = (N / R) x tst (row block, stage) units in row-block-major order, same config, same ring,
same per-unit work. No fixup: escape warps only hand stages back, the epilogue writes its sums to row block
(cta mod N / R). It answers one question: does the same pipeline on 132 SMs stream the qkv weights faster than on
96? A real stream-K adds per-segment epilogues, escape tables per segment and the partial-sum fixup on top.
lab/v_qksk.py = cand_vj_np2c.py + the proxy (bf16_proj extension renamed np2qs_). NP_QKSK unset = np2c exactly.
usage: python3 problems/decode_layer/rebase/lab/make_qksk.py"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
NP2C_MD5 = "ef265935566ed8d2a51754311754e448"
s = (HERE.parent / "cand_vj_np2c.py").read_text()
if hashlib.md5(s.encode()).hexdigest() != NP2C_MD5:
    sys.exit("cand_vj_np2c.py is not the np2c this generator was written for")


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:110]!r}")
    s = s.replace(old, new)


# kernel: unit ranges when dg bit 17 is set (CL 1, not fused)
sub("""  const int gs0 = (crank * tst) / CL;                  // this CTA's first stage (uneven split for CL = 3)
  const int nst = ((crank + 1) * tst) / CL - gs0;      // and its stage count""", """  const int gs0 = (crank * tst) / CL;                  // this CTA's first stage (uneven split for CL = 3)
  // NotPellew lab (OP3 stream-K timing proxy): dg bit 17 = gridDim.x CTAs over contiguous (row block, stage) units
  const bool skp = CL == 1 && !FUSE && ((dg >> 17) & 1);
  const int nrb = N / R;
  const int su0 = skp ? (int)(((long long)blockIdx.x * nrb * tst) / gridDim.x) : 0;
  const int nst = skp ? (int)(((long long)(blockIdx.x + 1) * nrb * tst) / gridDim.x) - su0
                      : ((crank + 1) * tst) / CL - gs0;      // and its stage count""")
sub("""  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;""", """  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;
  // (lab proxy) unit st of this CTA: weights of (row block u / tst, stage u % tst), x of that stage
#define NP_SKW(st) (skp ? Ws + ((size_t)((su0 + (st)) % tst) * nrb + (su0 + (st)) / tst) * WBY : wsrc + (size_t)(gs0 + (st)) * wstride)
#define NP_SKX(st) (skp ? (su0 + (st)) % tst : gs0 + (st))""")
sub("""      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * st);""",
    """      bulk_g2s(sbase + st * SST + XBY, NP_SKW(st), WBY, full0 + 8 * st);""")
sub("""      for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, (gs0 + st) * UPS);""",
    """      for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, NP_SKX(st) * UPS);""")
sub("""          bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
          if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);""",
    """          bulk_g2s(s0 + XBY, NP_SKW(st), WBY, full0 + 8 * slot);
          if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, NP_SKX(st) * UPS);""")
sub("""      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);""",
    """      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)(skp ? cta % nrb : cta) * pmax, pmax * 8, pbar);""")
sub("""        if ((st % NESC) != ew) {   // another warp's stage: skip its escapes, hand the slot back""",
    """        if (skp || (st % NESC) != ew) {   // another warp's stage: skip its escapes, hand the slot back (lab proxy: all)""")
sub("""    OutT* o = out + (size_t)tt * N + cta * R + row;""",
    """    OutT* o = out + (size_t)tt * N + (skp ? cta % nrb : cta) * R + row;""")
# host: grid and the dg bit for the qkv layer (N 2304) when sk2_set_skp(n) is on
sub("""static int g_sk2_pdl = 0;
void sk2_set_pdl(int64_t n) { g_sk2_pdl = (int)n; }
""", """static int g_sk2_pdl = 0;
void sk2_set_pdl(int64_t n) { g_sk2_pdl = (int)n; }
static int g_sk2_skp = 0;   // NotPellew lab (OP3 stream-K timing proxy): qkv sk2 launches with this many CTAs
void sk2_set_skp(int64_t n) { g_sk2_skp = (int)n; }
""")
sub("""    const int pdl = g_sk2_pdl;
    if (CL > 1 || pdl > 0) {""", """    const int pdl = g_sk2_pdl;
    const bool skp_ = g_sk2_skp > 0 && CL == 1 && !FUSE && N == 2304;   // (lab proxy)
    const int dgk = (int)dg | (skp_ ? (1 << 17) : 0);
    const unsigned gx = skp_ ? (unsigned)g_sk2_skp : (unsigned)(N / R * CL);
    if (CL > 1 || pdl > 0) {""")
sub("""      lc.gridDim = dim3(N / R * CL);""", """      lc.gridDim = dim3(gx);""")
sub("""      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg,""",
    """      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, dgk, dbg,""")
sub("""      kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,
                                                                               (uint32_t)base4, M, N, K, (int)dg, dbg,""",
    """      kern<<<gx, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,
                                                                               (uint32_t)base4, M, N, K, dgk, dbg,""")
sub("""void sk2_set_pdl(int64_t n);
\"\"\"""", """void sk2_set_pdl(int64_t n);
void sk2_set_skp(int64_t n);
\"\"\"""")
sub("""                'void sk2_set_pdl(int64_t) {}')""", """                'void sk2_set_pdl(int64_t) {}\\nvoid sk2_set_skp(int64_t) {}')""")
sub('''            functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl"],''',
    '''            functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl", "sk2_set_skp"],''')
sub('''            name=f"np2c_dl_okc_bf16proj_v86y4_{arch}"''', '''            name=f"np2qs_dl_okc_bf16proj_v86y4_{arch}"''')
sub("""    ext = bfp__get_ext()
    ext.sk2_set_pdl(bfp_SK2_PDL)
    ext.sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, bfp__sk2_tokr(m), dg, state["dummy"] if dbg is None else dbg)""",
    """    ext = bfp__get_ext()
    ext.sk2_set_pdl(bfp_SK2_PDL)
    import os as _sk_os   # NotPellew lab (OP3 stream-K timing proxy): NP_QKSK CTAs for the qkv launch
    ext.sk2_set_skp(int(_sk_os.environ.get("NP_QKSK", "0")) if layer == "qkv_gate" and _NP_QKSK_LIVE[0] else 0)
    ext.sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, bfp__sk2_tokr(m), dg, state["dummy"] if dbg is None else dbg)
    ext.sk2_set_skp(0)""")
# the proxy only after prepare(): its own checks (bf16_proj's route validation) must see correct qkv outputs
sub("""_BFP_LAYER = {"qkv": "qkv_gate",""", """_NP_QKSK_LIVE = [False]   # NotPellew lab (OP3 proxy): set at the end of prepare()
_BFP_LAYER = {"qkv": "qkv_gate",""")
sub("""    _np2_v18_prepare(weights, st, _np_t0)   # NotPellew np2 N3 (deadline-admitted; np1 behaviour if skipped / failed)
""", """    _np2_v18_prepare(weights, st, _np_t0)   # NotPellew np2 N3 (deadline-admitted; np1 behaviour if skipped / failed)
    _NP_QKSK_LIVE[0] = True   # NotPellew lab (OP3 proxy)
""")
(HERE / "v_qksk.py").write_text(s)
print(f"wrote v_qksk.py md5 {hashlib.md5(s.encode()).hexdigest()}")
