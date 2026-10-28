"""Generate a dirty-L2 candidate = rebase/cand_vj_np2b.py (read only, md5-checked; np2c is not a safe base, job 0393) with
`discard.global.L2` of dead intermediates in the glue kernels above 32 tokens, and optionally an evict_last store of the
live residual s1.

Why (MEASURED, gemm_largeT/HANDOFF.md 0410 / 0423 / 0426): dirty L2 lines left by earlier kernels are written back while
the next weight stream (cuBLAS pr / cuBLASLt un: no evict_first possible) evicts them, +3 us per 8 MB; a discarded
line is never written back (pr T256 +5.4 -> +1.9 us at 16 MB dirty).

Edits (tagged "NotPellew gld"), all gated on 32 < T (constexpr DISC / S1EL; the T <= 32 launches compile unchanged):
  D1 _boundary1: after its row sum of squares (a block-wide reduction, so every thread's loads of P are done), each
     program discards ITS OWN row t of P (the o projection's [T, 8192] output, read by no one else; S == 1 only).
  D2 _route: after its pooled sum of squares, each program discards its own row t of P (pooler + router FP32
     [T, 4608], read only by this program) and its own row t of h (bf16 [T, 8192]; h's only reader, the pr GEMM, has
     finished: launches above 32 tokens are plain stream-ordered, no PDL).
  D3 (variant b) _boundary1: s1 (the residual, read again by _boundary2) stored with eviction_policy="evict_last".
Ordering: the discard asm takes the reduced value as an input operand, so it cannot be scheduled before the
reduction (SASS of the judge's Triton 3.8 for sm_90: the CCTL.E.RML2 follows the reduction's BAR and the last LDG).
Lifetimes: problems/decode_layer/rebase/HANDOFF.md (Opus #1's map) + gemm_largeT/HANDOFF.md.

Variants: a = D1 + D2 (P_pr and h); b = a + D3; c = D1 + D3 (no route discards); d = D1 + D2 (P_pr only) + D3;
e = D1 + D2 (P_pr only); f = e + M1 / M2 (MoE WGS build: xA / xB discarded by all CTAs after the grid barrier,
each token's ybuf route rows by its CTA after the final combine); g = d + pinned cuBLASLt plans (FP32 out) for the
pooler+router GEMM at exactly T = 128 / 256; h = e + the same pinned plans (no D3: evict_last s1 survives the judge's
flush and the next call's qkv pays its write-back, 0479) (gld_lt_block.txt; job 0460 sweep: 21.65 / 26.61 us vs torch.mm 22.8 / 28.3).
usage: python3 problems/decode_layer/gemm_largeT/make_gld.py a|b|c|d|e|f|g|h [np2b|np2w] [clean]   (np2w output: cand_gld_<v>w.py; h np2w clean: cand_gld_hw2.py)
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
BASES = {  # base name -> (file, md5, output suffix); np2c is not a safe base (job 0393)
    "np2b": ("cand_vj_np2b.py", "37a338910e963c3c0c5640f288f0051c", ""),
    "np2w": ("cand_vj_np2w.py", "f94e8b59fd6080533f379383e6506085", "w"),   # np2b + skinny_tma WAR fix (dead on H200)
}
var = sys.argv[1]
base = sys.argv[2] if len(sys.argv) > 2 else "np2b"
CLEAN = len(sys.argv) > 3 and sys.argv[3] == "clean"   # freeze form: dead D3 / h-discard paths removed (h only)
SRC = HERE.parent / "rebase" / BASES[base][0]
NP2B_MD5 = BASES[base][1]
assert var in ("a", "b", "c", "d", "e", "f", "g", "h")
RP = var in ("a", "b", "d", "e", "f", "g", "h")    # route discards P_pr
RH = var in ("a", "b")          # route discards h
EL = var in ("b", "c", "d", "g")     # s1 evict_last
OUT = HERE / f"cand_gld_{var}{BASES[base][2]}{'2' if CLEAN else ''}.py"
assert not CLEAN or var == "h"
s = SRC.read_text()
if hashlib.md5(s.encode()).hexdigest() != NP2B_MD5:
    sys.exit(f"{SRC.name} is not the {base} this generator was written for")


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:100]!r}")
    s = s.replace(old, new)


sub('''# Full list and evidence: problems/decode_layer/rebase/NOTES.md (REVIEW GUIDE).
#''', f'''# Full list and evidence: problems/decode_layer/rebase/NOTES.md (REVIEW GUIDE).
# NotPellew gld (problems/decode_layer/gemm_largeT/make_gld.py, variant {var}): above 32 tokens the glue kernels
# discard (discard.global.L2) the dead rows they own after their last read, so no later weight stream has to write
# them back to DRAM{"; the residual s1 is stored evict_last" if EL else ""}. No change to any computed value.
#''')

sub('''@triton.jit
def _gate_ab(G, offs):''', f'''GLD_DISC = True               # NotPellew gld D1 / D2: discard dead glue rows above 32 tokens
GLD_S1EL = {EL!r}              # NotPellew gld D3: s1 stored evict_last above 32 tokens
GLD_RP = {RP!r}                # NotPellew gld D2: _route discards its P (pooler + router) row
GLD_RH = {RH!r}                # NotPellew gld D2: _route discards its h row


@triton.jit
def _gld_discard(base, NL: tl.constexpr, STEP: tl.constexpr, dep):
    """NotPellew gld: discard.global.L2 of NL 128-byte lines from pointer base (STEP elements per line). dep (a value
    reduced over the whole row) is an input operand, which orders the discards after every thread's loads."""
    ln = tl.arange(0, NL)
    addr = (base + ln * STEP).to(tl.int64, bitcast=True)
    d = tl.zeros([NL], dtype=tl.float32) + dep
    return tl.inline_asm_elementwise("discard.global.L2 [$1], 128;\\n mov.u32 $0, 0;", "=r,l,f", [addr, d],
                                     dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _gate_ab(G, offs):''')

# D1 / D3 in _boundary1
sub('''def _boundary1(P, S: tl.constexpr, T, STREAM, A1, B1, G, S1OUT, HOUT, USE_PDL: tl.constexpr = False):''',
    '''def _boundary1(P, S: tl.constexpr, T, STREAM, A1, B1, G, S1OUT, HOUT, USE_PDL: tl.constexpr = False,
               DISC: tl.constexpr = False, PLINE: tl.constexpr = 64, S1EL: tl.constexpr = False):''')
sub('''    n = a * tl.rsqrt(tl.sum(a * a, 0) / 8192.0 + 1e-8)
    s1 = a1v * stv + b1v * n
    tl.store(S1OUT + t * 8192 + offs, s1)
    hh = s1''', '''    ssa = tl.sum(a * a, 0)
    if DISC:   # NotPellew gld D1: P (S == 1) row t is read only by this program and dead after this read
        _gld_discard(P + t * 8192, 8192 // PLINE, PLINE, ssa)
    n = a * tl.rsqrt(ssa / 8192.0 + 1e-8)
    s1 = a1v * stv + b1v * n
    if S1EL:   # NotPellew gld D3: the residual is read again by _boundary2: keep it in L2
        tl.store(S1OUT + t * 8192 + offs, s1, eviction_policy="evict_last")
    else:
        tl.store(S1OUT + t * 8192 + offs, s1)
    hh = s1''')
# D2 in _route
sub('''def _route(P, S: tl.constexpr, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED: tl.constexpr, USE_PDL: tl.constexpr = False):''',
    '''def _route(P, S: tl.constexpr, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED: tl.constexpr, USE_PDL: tl.constexpr = False,
           H=None, DISC: tl.constexpr = False, DISCH: tl.constexpr = False):''')
sub('''    x = pooled * tl.rsqrt(tl.sum(pooled * pooled, 0) / 4096.0 + 1e-5) * gpre
    # BF16 activation, stored as exact fp16 in the MoE kernel's fragment-permuted layout''',
    '''    ssp = tl.sum(pooled * pooled, 0)
    if DISC:   # NotPellew gld D2: P row t (fp32 [4608]: 144 lines) is dead after this read
        _gld_discard(P + t * 4608, 128, 32, ssp)
        _gld_discard(P + t * 4608 + 4096, 16, 32, ssp)
    if DISCH:  # NotPellew gld D2: h row t (bf16 [8192]: 128 lines) is dead (its only reader, pr, has finished)
        _gld_discard(H + t * 8192, 128, 64, ssp)
    x = pooled * tl.rsqrt(ssp / 4096.0 + 1e-5) * gpre
    # BF16 activation, stored as exact fp16 in the MoE kernel's fragment-permuted layout''')
# call sites
sub('''        _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''',
    '''        gld = GLD_DISC and T > 32 and S == 1 and P.dtype in (torch.bfloat16, torch.float32)   # NotPellew gld
        _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T),
                         DISC=gld, PLINE=128 // P.element_size(), S1EL=GLD_S1EL and T > 32)''')
sub('''        _route[(T,)](P, S, T, state["bias"], state["g_preexp"], ids, wts, xm, data["local_start"], lids,
                     PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''',
    '''        _route[(T,)](P, S, T, state["bias"], state["g_preexp"], ids, wts, xm, data["local_start"], lids,
                     PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T),
                     H=h, DISC=GLD_RP and T > 32 and S == 1 and P.dtype == torch.float32,
                     DISCH=GLD_RH and T > 32 and S == 1)   # NotPellew gld D2''')
if var == "f":
    # own MoE extension names (changed CUDA source; np2b and f are loaded in one process by the A/B)
    sub('name=f"np2b_dl_okc_moe_w4a16_v216x_{tag}_sm{arch}",', 'name=f"gldf_dl_okc_moe_w4a16_v216x_{tag}_sm{arch}",')
    sub("#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)",
        """#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)
#endif
#ifndef OKC_GLD
#define OKC_GLD 1  // NotPellew gld M1 / M2: WGS discards its dead scratch (xA / xB, ybuf route rows) after the last read""")
    sub("""    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
  }""", """    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
  }
#if OKC_WGS && OKC_GLD
  {  // NotPellew gld M1: phases A and B are over everywhere (grid barrier): every TMA read of xA / xB has completed and
     // the next read of a row is in a later launch, after that launch rewrites it. Discard them so no later weight
     // stream writes them back. (Padding rows were never defined: they hold whatever an earlier launch left there.)
    const long nl = (long)S.jrow[S.njF + S.njS] * (HD * 2 / 128);   // 128-byte lines per buffer
    for (long i = (long)blockIdx.x * NT + tid; i < nl; i += (long)gridDim.x * NT) {
      asm volatile("discard.global.L2 [%0], 128;\\n" ::"l"(reinterpret_cast<char*>(p.xA) + i * 128) : "memory");
      asm volatile("discard.global.L2 [%0], 128;\\n" ::"l"(reinterpret_cast<char*>(p.xB) + i * 128) : "memory");
    }
  }
#endif""")
    sub("""      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token""", """      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
#if OKC_GLD
      // NotPellew gld M2: this token's route rows of ybuf are read only by this CTA (both passes done: every thread
      // consumed its loads before the barrier above); line l of a row = threads 4l..4l+3's columns
      if (tid < HD / 32) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[sl] >= 0) asm volatile("discard.global.L2 [%0], 128;\\n" ::"l"(p.ybuf + (size_t)qv[sl] * HD + tid * 32) : "memory");
      }
#endif""")
if var in ("g", "h"):
    sub("""    if pick is True or pick == "bfp":       # above BFP_MAX_T a bfp pick runs as cuBLAS (measured in the chain)""",
        """    if name == "pr" and state is not None and T in state.get("gld_lt", {}):   # NotPellew gld G1: pinned FP32-out plan
        plan, idx = state["gld_lt"][T]
        out = torch.empty((T, N), device=x.device, dtype=torch.float32)
        if x.is_contiguous() and x.data_ptr() % 256 == 0 and plan.run(x, out, idx) == 0:
            return out.view(1, T, N), 1
    if pick is True or pick == "bfp":       # above BFP_MAX_T a bfp pick runs as cuBLAS (measured in the chain)""")
    sub("""    _np2_v18_prepare(weights, st, _np_t0)   # NotPellew np2 N3 (deadline-admitted; np1 behaviour if skipped / failed)""",
        """    _np2_v18_prepare(weights, st, _np_t0)   # NotPellew np2 N3 (deadline-admitted; np1 behaviour if skipped / failed)
    _gld_lt_prepare(st, _np_t0)             # NotPellew gld G1 (deadline-admitted; torch.mm if skipped / failed)""")
    sub("def _np2b_v18_prepare(weights):", (HERE / "gld_lt_block.txt").read_text() + "def _np2b_v18_prepare(weights):")
if CLEAN:   # review cleanup (Kimi / KernelLab 10-28): drop the paths h never takes (D3 s1 evict_last, h discard)
    sub("GLD_S1EL = False              # NotPellew gld D3: s1 stored evict_last above 32 tokens\n", "")
    sub("GLD_RH = False                # NotPellew gld D2: _route discards its h row\n", "")
    sub("DISC: tl.constexpr = False, PLINE: tl.constexpr = 64, S1EL: tl.constexpr = False):",
        "DISC: tl.constexpr = False, PLINE: tl.constexpr = 64):")
    sub("""    if S1EL:   # NotPellew gld D3: the residual is read again by _boundary2: keep it in L2
        tl.store(S1OUT + t * 8192 + offs, s1, eviction_policy="evict_last")
    else:
        tl.store(S1OUT + t * 8192 + offs, s1)
""", """    tl.store(S1OUT + t * 8192 + offs, s1)
""")
    sub("           H=None, DISC: tl.constexpr = False, DISCH: tl.constexpr = False):", "           DISC: tl.constexpr = False):")
    sub("""    if DISCH:  # NotPellew gld D2: h row t (bf16 [8192]: 128 lines) is dead (its only reader, pr, has finished)
        _gld_discard(H + t * 8192, 128, 64, ssp)
""", "")
    sub("DISC=gld, PLINE=128 // P.element_size(), S1EL=GLD_S1EL and T > 32)", "DISC=gld, PLINE=128 // P.element_size())")
    sub("""                     H=h, DISC=GLD_RP and T > 32 and S == 1 and P.dtype == torch.float32,
                     DISCH=GLD_RH and T > 32 and S == 1)   # NotPellew gld D2""",
        """                     DISC=GLD_RP and T > 32 and S == 1 and P.dtype == torch.float32)   # NotPellew gld D2""")
    sub("""# dev/r13_hybrid lane), used here only for qkv / o / unpooler at 65 <= T <= 256. Only the parts used are included,
# as plain source copied unchanged; that section lists what was removed and why.""",
        """# dev/r13_hybrid lane), used here only for qkv / o / unpooler at 65 <= T <= 256, and (NotPellew gld G1, section
# 'NotPellew gld G1') its LtPlan with an FP32 output descriptor for the pooler + router GEMM at T = 128 / 256. Only the
# parts used are included, as plain source copied unchanged; that section lists what was removed and why.""")
    assert "S1EL" not in s and "DISCH" not in s and "GLD_RH" not in s
OUT.write_text(s)
print(f"wrote {OUT} md5 {hashlib.md5(s.encode()).hexdigest()}")
