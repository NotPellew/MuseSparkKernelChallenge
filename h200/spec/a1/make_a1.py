#!/usr/bin/env python3
"""A1: build the stamped COPY of the attention board kernel hard3 (write-only %globaltimer / clock64 stamps).

  python3 make_a1.py [--hard3 PATH] [--out PATH]      (default out: h200/spec/a1/a1_hard3_stamps.py)

The copy is hard3 (h200/candidates/attention_decode/board1030_hard3/cand_vj_hard3.py, md5 8c222e43) plus:
  * the phase sites of the 0276 probe (DBG(16)..DBG(22); problems/attention_decode/sliding/cand_phase.py), now with clock64;
  * per-step stamps INSIDE one KV tile (tile 0 of a CTA) and in the finalize chain (slots 24-35, see README.md);
  * the debug switches OKC_DBGON=1, DBGSTRIDE=128 and a new extension name.
Every inserted line carries `// A1STAMP`; macro / replaced blocks sit between `// A1STAMP-BEGIN` and `// A1STAMP-END`.
a1_audit.py removes exactly those and must reproduce hard3 byte for byte (minus the replaced originals).
Stamps are issued by two threads per CTA: thread 0 (slot k) and the CTA's last warp, lane 0 (slot k + 16).
"""
import argparse
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
HARD3 = os.path.join(ROOT, "h200/candidates/attention_decode/board1030_hard3/cand_vj_hard3.py")
HARD3_MD5 = "8c222e4322b21dd8276caeada0aea432"
M = "// A1STAMP"

# replaced originals (exact text, each must occur exactly once in hard3): (original, replacement lines)
REPLACED = [
    ("#define DBGSTRIDE (OKC_SEGDBG ? 64 : 16)\n", ["#define DBGSTRIDE 128   // A1: ns stamps [0:64], clock64 stamps [64:128]"]),
    ("#define OKC_DBGON 0     // phase timestamps (diagnostic builds): compiled out, the checks cost cold instructions\n",
     ["#define OKC_DBGON 1     // A1: stamps on"]),
    ("""#define DBG(k)                                                                                      \\
  if (OKC_DBGON && p.dbg && threadIdx.x == 0)                                                       \\
    p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k)] = gtime();
""", """__device__ __forceinline__ int a1_dep(float v) {   // 1 iff v is a NaN: a data dependence the compiler cannot fold; stalls the stamp until v exists
  int r;
  asm volatile("{ .reg .pred q; setp.nan.f32 q, %1, %1; selp.s32 %0, 1, 0, q; }" : "=r"(r) : "f"(v));
  return r;
}
#define DBG(k) do { if (OKC_DBGON && p.dbg && threadIdx.x == 0) { \\
  const long long _ns = gtime(); const long long _cy = clock64(); \\
  const int _base = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE; \\
  p.dbg[_base + (k)] = _ns; p.dbg[_base + 64 + (k)] = _cy; } } while (0);
// A1 in-tile / finalize stamps (slots 24..35): thread 0 -> slot k, the CTA's last warp (lane 0) -> slot k + 16
#define A1STP(k) do { if (OKC_DBGON && p.dbg && (threadIdx.x == 0 || threadIdx.x == NT - 32)) { \\
  const int _o = threadIdx.x ? 16 : 0; const long long _ns = gtime(); const long long _cy = clock64(); \\
  const int _base = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE; \\
  p.dbg[_base + (k) + _o] = _ns; p.dbg[_base + 64 + (k) + _o] = _cy; } } while (0)
#define A1STPD(k, v) do { if (OKC_DBGON && p.dbg && (threadIdx.x == 0 || threadIdx.x == NT - 32)) { \\
  const int _o = threadIdx.x ? 16 : 0; const int _d = a1_dep(v); const long long _ns = gtime() + _d; const long long _cy = clock64() + _d; \\
  const int _base = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE; \\
  p.dbg[_base + (k) + _o] = _ns; p.dbg[_base + 64 + (k) + _o] = _cy; } } while (0)
"""),
    ('        name=f"okc_attn_v298h3{tag}_{arch}",\n', ['        name=f"okc_attn_a1stamps{tag}_{arch}",']),
]

# insertions: (anchor text, where, inserted lines)  where: "before" the anchor's first line / "after" its last line
INS = [
    # ---- 0276 phase sites (comparable with problems/attention_decode/sliding/results/phase_job0276.json) ----
    ("  // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----\n", "before", ["  DBG(16);"]),
    ("  // ---- 2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land ----\n", "before", ["  DBG(17);"]),
    ("  // ---- 3. while they load: RoPE table, queries, the block's new keys / values ----\n", "before", ["  DBG(18);"]),
    ("  PROF_INIT\n  for (int i = 0; i < ntiles; ++i) {\n", "before", ["  DBG(19);"]),
    ("  const int nit = S2 ? ((ntiles + 1) >> 1) : (F2 ? 0x7fffffff : ntiles);\n", "before", ["  DBG(19);"]),
    ("  constexpr bool MRG2 = OKC_MERGE2;   // (the cluster path returned above)\n", "before", ["  DBG(20);"]),
    ("  if (OKC_MRGDBG) DBG(6);   // (debug: every thread's reds performed)\n", "after", ["  DBG(21);"]),
    ("  }\n  return true;\n}\n\n// Flat grids whose CTAs are all resident", "before@  return true;", ["  DBG(22);"]),
    # ---- L == 1 tile loop (sd1): 24 issue done, 25 K frags in registers, 26 QK done, 27 softmax done, 28 PV done ----
    ("      PROF_MARK(1);\n    }\n\n#if OKC_NOCOMPUTE\n", "before@#if OKC_NOCOMPUTE", ["    if (i == 0) A1STP(24);"]),
    ("#pragma unroll\n    for (int nt = 0; nt < 4; ++nt) {   // (scout: unpadded quads;", "before",
     ["    if (i == 0) A1STPD(25, __uint_as_float(kw[3][3]) + __uint_as_float(kw[0][0]));"]),
    ("    PROF_MARK(2);\n    if (!interior) {\n#pragma unroll\n      for (int nt = 0; nt < 4; ++nt)\n#pragma unroll\n        for (int e = 0; e < 2; ++e) {\n          const int pos = t0 + 32 * wsub",
     "before", ["    if (i == 0) A1STPD(26, s[3][1] + s[0][0]);"]),
    ("#endif\n#pragma unroll\n      for (int ks = 0; ks < (OKC_XHALFPV ? 1 : 2); ++ks) {", "after@#endif",
     ["      if (i == 0) A1STPD(27, s[3][1] + s[0][0] + l_r[0]);"]),
    ("    if constexpr (WS) {   // this warp is done with the stage\n      __syncwarp();\n      if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[(tb + i) % STAGES]);\n    }\n    PROF_MARK(3);\n    PROF_TILE;\n    if (i == 0) DBG(13);\n#if OKC_SEGDBG",
     "before", ["    if (i == 0) A1STPD(28, o[0][0][0] + o[0][7][2] + o[0][3][1]);"]),
    # ---- L == 8 tile loop (sv1): 24 QK wgmma issued, 25 V^T written, 26 pre QK wait, 27 QK landed, 28 mask/offset done,
    #      29 P half 0 packed, 30 P half 1 packed, 31 PV landed ----
    ("    wgmma_commit();\n    if constexpr (OKC_QKFIRST && !WS && !Cfg<L, FLAT>::S2) {", "before@    if constexpr (OKC_QKFIRST", ["    if (i == 0) A1STP(24);"]),
    ("    if constexpr (PTR) {\n    } else if (LSYNC || LSYNCN) {   // (OKC_LATESYNC / N: fence + barrier just before the PV)\n", "before", ["    if (i == 0) A1STP(25);"]),
    ("    PROF_MARK(2);\n    wgmma_wait<0>();\n", "before", ["    if (i == 0) A1STP(26);"]),
    ("    PROF_MARK(3);\n\n    const bool common_t", "before@    const bool common_t", ["    if (i == 0) A1STP(27);"]),
    ("    PROF_MARK(4);\n", "before", ["    if (i == 0) A1STP(28);"]),
    ("        if constexpr (PVSPLIT) {   // each half of P goes to the tensor cores as soon as it is packed\n", "after",
     ["          if (i == 0) A1STP(29 + kk);"]),
    ("        if constexpr (OKC_PVSPLIT == 1) {   // done before the next tile (no wgmma in flight across the loop edge)\n          wgmma_wait<0>();\n",
     "after", ["          if (i == 0) A1STP(31);"]),
    # ---- merge: 35 = both key halves' state combined in registers / smem (L == 1; before the reduction) ----
    ("      do_red = false;\n    }\n  }\n  if (M_CL) {\n", "before@  if (M_CL) {", ["  A1STP(35);"]),
    # ---- finalize chain: 32 inputs loaded, 33 normalized / gated (store not yet issued), 34 stores issued ----
    # last-CTA finalize (fin_nc1, nc == 1; sd1 and the q8 non-coop plans)
    ("#pragma unroll\n    for (int u = 0; u < GP; ++u) {\n      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);\n      const int j = rr >> 4, hh = rr & 15;\n      float* acc",
     "before", ["    if (p0 == 0) A1STPD(32, xa[GP - 1].x + lc[GP - 1] + __uint_as_float(graw[GP - 1].x));"]),
    ("      if (!dry) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;\n    }\n  }\n}\n",
     "fin-nc1", None),
    # cooperative slice finalize (sv1: coop = 1)
    ("      sum_copies<L>(p, bp, j, hh, part, act, y, lsum);\n      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;\n      float ss = 0.f;\n#pragma unroll\n      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }\n      ss += __shfl_xor_sync(0xffffffffu, ss, 1);",
     "coop-sum", None),
    ("      if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;\n    }\n    if (!OKC_SENSE && !OKC_SENSE2 && !OKC_PARITY) {\n",
     "coop-store", None),
]


def blk(lines):
    return "".join(l + "   " + M + "\n" for l in lines)


def build(src):
    out = src
    # 1. replaced originals
    for orig, repl in REPLACED:
        assert out.count(orig) == 1, f"replaced text occurs {out.count(orig)}x: {orig[:70]!r}"
        if isinstance(repl, str):      # multi-line macro block (C++)
            new = "// A1STAMP-BEGIN\n" + repl + "// A1STAMP-END\n"
        elif repl[0].startswith("        name="):   # python line: `#` comment, single line
            new = repl[0] + "  # A1STAMP\n"
        else:
            new = "// A1STAMP-BEGIN\n" + "\n".join(repl) + "\n// A1STAMP-END\n"
        out = out.replace(orig, new)
    # 2. insertions
    for anchor, where, lines in INS:
        assert out.count(anchor) == 1, f"anchor occurs {out.count(anchor)}x: {anchor[:80]!r}"
        i = out.index(anchor)
        if where == "before":
            out = out[:i] + blk(lines) + out[i:]
        elif where == "after":
            j = i + len(anchor)
            out = out[:j] + blk(lines) + out[j:]
        elif where.startswith("before@") or where.startswith("after@"):
            mode, sub = where.split("@", 1)
            k = out.index(sub, i)
            assert k < i + len(anchor), "marker outside anchor"
            if mode == "before":
                k = out.rfind("\n", 0, k) + 1                  # start of the marker's line
            else:
                k = out.index("\n", k) + 1                     # end of the marker's line
            out = out[:k] + blk(lines) + out[k:]
        elif where == "fin-nc1":
            j = i + len(anchor)
            tail_end = "    }\n  }\n}\n"
            assert anchor.endswith(tail_end)
            # stamps: 33 before the store of the first pass group, 34 after the pass loop
            k = i + anchor.index("      if (!dry) *reinterpret_cast")
            out = out[:k] + blk(["      if (p0 == 0) A1STPD(33, __uint_as_float(ov.x) + __uint_as_float(ov.w));"]) + out[k:]
            j += len(blk(["      if (p0 == 0) A1STPD(33, __uint_as_float(ov.x) + __uint_as_float(ov.w));"]))
            e = j - len("}\n")
            out = out[:e] + blk(["  A1STP(34);"]) + out[e:]
        elif where == "coop-sum":
            k = i + len("      sum_copies<L>(p, bp, j, hh, part, act, y, lsum);\n")
            out = out[:k] + blk(["      if (rbase == r_lo) A1STPD(32, y[0] + y[7] + lsum);"]) + out[k:]
        elif where == "coop-store":
            k = i
            out = out[:k] + blk(["      if (rbase == r_lo) A1STPD(33, __uint_as_float(ov.x) + __uint_as_float(ov.w));"]) + out[k:]
            # 34: after the row loop, before the counter reset
            anchor2 = "    if (!OKC_SENSE && !OKC_SENSE2 && !OKC_PARITY) {\n"
            kk = out.index(anchor2, k)
            out = out[:kk] + blk(["    A1STP(34);"]) + out[kk:]
        else:
            raise SystemExit("bad where " + where)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard3", default=HARD3)
    ap.add_argument("--out", default=os.path.join(HERE, "a1_hard3_stamps.py"))
    a = ap.parse_args()
    raw = open(a.hard3, "rb").read()
    assert hashlib.md5(raw).hexdigest() == HARD3_MD5, "hard3 md5 mismatch"
    out = build(raw.decode())
    open(a.out, "w").write(out)
    print("wrote", a.out, hashlib.md5(out.encode()).hexdigest())


if __name__ == "__main__":
    main()
