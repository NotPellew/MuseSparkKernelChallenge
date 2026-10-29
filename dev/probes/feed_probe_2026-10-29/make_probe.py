#!/usr/bin/env python3
"""Generate fp_c1b.py: a copy of c1b (problems/moe_w4a16/unitready/cand_push_c1b.py, md5 asserted) with two DORMANT
dev macros for the feed probe (all asserted string edits; with neither macro set the kernel source is c1b's):

  OKC_FPT=1       trace build: every weight TMA issue (the 5 cp.async.bulk sites that copy one 36 KB unit from
                  p.wAu/wBu, p.wAf/wBf/wAn/wBn, p.wAs/wBs) appends its global source address to scratch[3]
                  (int64: [0, G) per-CTA counters, then G x FPT_CAP addresses in issue order). Output stays exact.
  OKC_FPNOMATH=1  V2 "no math": routing, flags / barriers, gather / scatter, every weight TMA and the smem reads of
                  codes + scales are kept; dequant and MMA are removed. Skinny WS loop (TINY / TINY2 / MID builds):
                  the loaded code / scale / x words are XOR-folded into the accumulators (the XOR sink) and leave
                  through the unchanged epilogue (one partial per unit). WGS loop (bs >= 32): needs -DOKC_WGSX=1
                  (no wgmma); the raw code / scale words are XOR-folded into the accumulator d instead of dequant.
  OKC_FPNOFIN=1   V2f (needs OKC_FPNOMATH=1): V2 with the whole final pass (WGS 2-pass OKC_WGSFINSS final, the skinny
                  FINCOL final and the row final) compiled out. The grid barrier and the per-launch flag zeroing before
                  it are kept. The removed region contains no weight TMA site (asserted below), so V2f's unit order and
                  bytes are V2's. (REVIEW_opus1 M1: V2 keeps the final, 4.0 us at bs32, so Rule A reads V2f-V3.)
  Also: extension prefix okc_moe_w4a16_fp29_ (no cache collision with c1b).

  python3 dev/probes/feed_probe_2026-10-29/make_probe.py     (repo root; writes fp_c1b.py next to this file)
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SRC = os.path.join(ROOT, "problems/moe_w4a16/unitready/cand_push_c1b.py")
C1B_MD5 = "832a2eaefea0f102a92c17009a3010a7"
TMA = 'asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX'


def rep(t, old, new, n=1):
    c = t.count(old)
    assert c == n, (c, n, old[:90])
    return t.replace(old, new)


def main():
    raw = open(SRC, "rb").read()
    assert hashlib.md5(raw).hexdigest() == C1B_MD5, "c1b changed"
    t = raw.decode()
    t = rep(t, 'name=f"okc_moe_w4a16_c1b_{tag}', 'name=f"okc_moe_w4a16_fp29_{tag}')
    # CPython truncates the PyInit_<name> lookup to 200 chars (dynload_shlib "%.200s"): the V2f MID build's name is 201
    # chars and fails to import. Names over 190 chars become okc_moe_w4a16_fp29_long<sha1 of the name>_sm<arch>.
    t = rep(t, 'name=f"okc_moe_w4a16_fp29_{tag}_sm{arch}",',
            'name=(lambda n: n if len(n) <= 190 else "okc_moe_w4a16_fp29_long%s_sm%s" % (__import__("hashlib").sha1(n.encode()).hexdigest()[:16], arch))(f"okc_moe_w4a16_fp29_{tag}_sm{arch}"),')
    # macro defaults (next to OKC_WGSX's)
    t = rep(t, "#ifndef OKC_WGSX\n",
            "#ifndef OKC_FPT\n#define OKC_FPT 0  // feed probe: trace the weight TMA source addresses into p.dbg\n#endif\n"
            "#ifndef OKC_FPNOMATH\n#define OKC_FPNOMATH 0  // feed probe V2: no dequant / MMA, loaded words XOR-folded\n#endif\n"
            "#ifndef OKC_FPNOFIN\n#define OKC_FPNOFIN 0  // feed probe V2f: the final pass compiled out (V2 + this)\n#endif\n"
            "#if OKC_FPNOFIN && !OKC_FPNOMATH\n#error \"OKC_FPNOFIN is a V2 variant: it needs OKC_FPNOMATH=1\"\n#endif\n"
            "#ifndef OKC_WGSX\n")
    # trace recorder (after DBG, which already uses p.dbg)
    t = rep(t, "#define DBG(k) do {",
            "#if OKC_FPT\n#define FPT_CAP 4096\n"
            "#define FPT_REC(s) do { if (p.dbg) { const unsigned long long fpt_i = atomicAdd(p.dbg + blockIdx.x, 1ull); "
            "if (fpt_i < FPT_CAP) p.dbg[gridDim.x + (size_t)blockIdx.x * FPT_CAP + fpt_i] = (unsigned long long)(s); } } while (0)\n"
            "#else\n#define FPT_REC(s) do { } while (0)\n#endif\n#define DBG(k) do {")
    # every weight unit copy: record its source (all 5 sites copy UNIT_BYTES from a pointer named src)
    t = rep(t, TMA + ' " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n',
            "FPT_REC(src); " + TMA + ' " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n', n=5)
    # V2 skinny WS loop: the unit's dequant + mma.sync -> XOR fold of the loaded code, scale and x words
    i0 = t.index("__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring")
    a = t.index("#pragma unroll\n      for (int st = 0; st < 4; ++st) {\n        uint32_t r0, r1, r2, r3;\n#if OKC_XNODQ", i0)
    end_mark = "#endif\n      }\n    }\n#if OKC_NACC == 4 && !OKC_XNOMMA"
    b = t.index(end_mark, a) + len("#endif\n      }\n")
    body = t[a:b]
    t = t[:a] + ("#if OKC_FPNOMATH\n"
                 "      acc[c & 3] = __uint_as_float(__float_as_uint(acc[c & 3]) ^ w.x ^ w.y ^ w.z ^ w.w ^ (c == 0 ? sc.x ^ sc.y ^ sc.z ^ sc.w : 0u)\n"
                 "                                   ^ b[0] ^ b[1] ^ b[2] ^ b[3] ^ b[4] ^ b[5] ^ b[6] ^ b[7]);\n"
                 "#else\n" + body + "#endif\n") + t[b:]
    # V2 WGS loop
    t = rep(t, "  float d[WGS_NT][4];  // written first",
            "#if OKC_FPNOMATH\n  static_assert(OKC_WGSX & 1, \"OKC_FPNOMATH in the WGS build needs -DOKC_WGSX=1\");\n"
            "  float d[WGS_NT][4] = {};\n#else\n  float d[WGS_NT][4];  // written first")
    t = rep(t, "(no zeroing: ptxas would serialize the wgmmas, C7513)\n",
            "(no zeroing: ptxas would serialize the wgmmas, C7513)\n#endif\n")
    t = rep(t, "          uint32_t r0, r1, r2, r3;\n          dq4(q, r0, r1, r2, r3);\n",
            "#if OKC_FPNOMATH\n          af[ci & 1][jj][0] = q; af[ci & 1][jj][1] = scg.x; af[ci & 1][jj][2] = scg.y; af[ci & 1][jj][3] = q >> 16;\n"
            "#else\n          uint32_t r0, r1, r2, r3;\n          dq4(q, r0, r1, r2, r3);\n")
    t = rep(t, "          af[ci & 1][jj][2] = bmul2(r2, sg); af[ci & 1][jj][3] = bmul2(r3, s8);\n#endif\n        }\n        wg_fence();\n",
            "          af[ci & 1][jj][2] = bmul2(r2, sg); af[ci & 1][jj][3] = bmul2(r3, s8);\n#endif\n#endif\n        }\n        wg_fence();\n")
    t = rep(t, "          if (FIRST && ci == 0 && jj == 0)\n            WGSMMA<NTT>::mma0(",
            "#if OKC_FPNOMATH\n          d[0][jj & 3] = __uint_as_float(__float_as_uint(d[0][jj & 3]) ^ af[ci & 1][jj][0] ^ af[ci & 1][jj][1]"
            " ^ af[ci & 1][jj][2] ^ af[ci & 1][jj][3]);\n          (void)xd;\n#else\n"
            "          if (FIRST && ci == 0 && jj == 0)\n            WGSMMA<NTT>::mma0(")
    t = rep(t, "                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));\n",
            "                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));\n#endif\n")
    # V2f: compile out the final pass (everything from the final's #if chain to its #endif before DBG(5))
    f0 = "  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]\n#if OKC_WGS && OKC_WGSFINSS\n"
    f1 = "#endif\n  DBG(5);  // nothing to reset at exit"
    assert t.count(f0) == 1 and t.count(f1) == 1
    i, j = t.index(f0), t.index(f1)
    assert i < j
    region = t[i:j]
    assert "FPT_REC" not in region and "cp.async.bulk" not in region, "final region holds a weight TMA site"
    assert "p.ctr" not in region and "doneA" not in region and "atomicAdd(bc" not in region, "final region holds sync state"
    t = t[:i] + "#if !OKC_FPNOFIN\n" + t[i:j] + "#endif\n#endif  // !OKC_FPNOFIN\n" + t[j + len("#endif\n"):]
    out = os.path.join(HERE, "fp_c1b.py")
    open(out, "w").write(t)
    print("wrote", out, hashlib.md5(t.encode()).hexdigest())


if __name__ == "__main__":
    main()
