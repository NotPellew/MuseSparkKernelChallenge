#!/usr/bin/env python3
"""Generate the full-layer q_len 8 lab file from the pinned hard3 (vjeux Apache-2.0 + K2).

lab_fq8.py = hard3 + lab-only hooks, every one OFF by default (no flags: hard3's code path), and a
distinct load_inline name. Hooks (all only touch attn_kernel<8, true> = the flat q_len 8 kernel):

  FQ_NOLOAD=1   producers issue no K/V copies (still arrive on the stage barriers): consumer-only time
  FQ_NOLOAD=2   ... and no page-index loads either
  FQ_NOCOMP=1   consumers only wait for each stage and release it: load-only time
  FQ_NOEXP=1    P = e4m3(score) without the exponential (MUFU removed; offset test off)
  OKC_XP_NOTR=1 (upstream hook) no V transpose
  FQ_STAMP=1    per-warp clock() sums of five consumer phases into p.dbg[65536 + 8 * (cta * warps + warp)]
  FQ_PVDEFER=1  candidate: the PV wgmma stays in flight across the tile edge (the next tile's existing
                OKC_PVW1 wait<1> after its QK^T issue retires it) instead of a wait<0> at the tile end
  FQ_PVDEFER=2  ... and that wait moves after the V transpose (one wait<0> covers PV(i-1) and QK(i))

FQ_NOLOAD / FQ_NOCOMP / FQ_NOEXP / XP_NOTR give WRONG results (timing ablations only).
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "rebase" / "cand_vj_hard3.py"
BASE_MD5 = "8c222e4322b21dd8276caeada0aea432"


def sub(s, old, new, count=1):
    n = s.count(old)
    if n != count:
        raise SystemExit(f"anchor found {n}x (want {count}): {old[:90]!r}")
    return s.replace(old, new)


def lab_source():
    s = BASE.read_text()
    if hashlib.md5(s.encode()).hexdigest() != BASE_MD5:
        raise SystemExit("hard3 md5 changed")
    s = sub(s, 'name=f"okc_attn_v298h3{tag}_{arch}"', 'name=f"okc_attn_fq8lab{tag}_{arch}"')
    s = sub(s, "# okc: problem=muse_attention_decode\n",
            "# okc: problem=muse_attention_decode\n# LAB FILE (fullq8/make_lab.py): hard3 + off-by-default lab hooks. Not a submission.\n")
    # hook defaults
    s = sub(s, "#define OKC_XP_NOEXP 0     // timing experiments only: P = scores (no exponentials)\n#endif\n",
            "#define OKC_XP_NOEXP 0     // timing experiments only: P = scores (no exponentials)\n#endif\n"
            "#ifndef FQ_NOLOAD\n#define FQ_NOLOAD 0\n#endif\n"
            "#ifndef FQ_NOCOMP\n#define FQ_NOCOMP 0\n#endif\n"
            "#ifndef FQ_NOEXP\n#define FQ_NOEXP 0\n#endif\n"
            "#ifndef FQ_STAMP\n#define FQ_STAMP 0\n#endif\n"
            "#ifndef FQ_PVDEFER\n#define FQ_PVDEFER 0\n#endif\n"
            "#ifndef FQ_PFD\n#define FQ_PFD 1\n#endif\n")
    # FQ_NOLOAD: producer K/V copies (flat q_len 8 only)
    s = sub(s, "#if OKC_PFAST\n        // common tiles (every row cached, page size 1, caches below 4 GB)",
            "if (!(FQ_NOLOAD && L == 8)) {\n#if OKC_PFAST\n        // common tiles (every row cached, page size 1, caches below 4 GB)")
    s = sub(s, "        cp_async_mbar_arrive(&S.full[st]);\n        if (x == 0 && q == 0) FPRO_STAMP(43);",
            "        }   // (FQ_NOLOAD)\n        cp_async_mbar_arrive(&S.full[st]);\n        if (x == 0 && q == 0) FPRO_STAMP(43);")
    s = sub(s, "          load_pages(x + 1, pgn);   // in flight while this tile's copies issue",
            "          if (!(FQ_NOLOAD >= 2 && L == 8)) load_pages(x + 1, pgn);   // in flight while this tile's copies issue")
    # FQ_PFD: q_len 8 flat producer page-index register prefetch distance (hard3: 1 tile ahead)
    s = sub(s, "      if constexpr (!TMAPG_ON) load_pages(0, pg);\n",
            "      if constexpr (!TMAPG_ON) load_pages(0, pg);\n"
            "      constexpr int PFD = (L == 8) ? FQ_PFD : 1;\n"
            "      int pg1[PK], pg2[PK];\n"
            "      if constexpr (!TMAPG_ON && PFD >= 2) load_pages(1, pg1);\n"
            "      if constexpr (!TMAPG_ON && PFD >= 3) load_pages(2, pg2);\n")
    s = sub(s, "load_pages(x + 1, pgn);   // in flight while this tile's copies issue",
            "load_pages(x + PFD, pgn);   // in flight while this tile's copies issue")
    s = sub(s, "          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];\n",
            "          for (int k = 0; k < PK; ++k) {\n"
            "            if constexpr (PFD == 3) { pg[k] = pg1[k]; pg1[k] = pg2[k]; pg2[k] = pgn[k]; }\n"
            "            else if constexpr (PFD == 2) { pg[k] = pg1[k]; pg1[k] = pgn[k]; }\n"
            "            else pg[k] = pgn[k];\n          }\n")
    # FQ_STAMP declarations (q_len 8 loop)
    s = sub(s, "  PROF_INIT\n  // OKC_TURN (flat producer mode)",
            "#if FQ_STAMP\n  uint32_t fq_c = (uint32_t)clock(), fq_a0 = 0, fq_a1 = 0, fq_a2 = 0, fq_a3 = 0, fq_a4 = 0;\n"
            "#define FQ_MARK(k) do { if constexpr (WS) { const uint32_t _t = (uint32_t)clock(); fq_a##k += _t - fq_c; fq_c = _t; } } while (0)\n"
            "#else\n#define FQ_MARK(k)\n#endif\n"
            "  PROF_INIT\n  // OKC_TURN (flat producer mode)")
    # mark 0: stage wait (+ rare patch / barrier)
    s = sub(s, "      // (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's\n"
               "      // buffer, so the tile needs no warpgroup barrier before its transpose)\n      PROF_MARK(0);",
            "      // (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's\n"
               "      // buffer, so the tile needs no warpgroup barrier before its transpose)\n      FQ_MARK(0);\n      PROF_MARK(0);")
    # FQ_NOCOMP: consumers only release the stage
    s = sub(s, "    const int st = ADDR ? st_c : (tb + i) % STAGES;\n    const uint32_t kaddr",
            "#if FQ_NOCOMP\n    if constexpr (WS && L == 8) {\n"
            "      if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[ADDR ? st_c : (tb + i) % STAGES]);\n"
            "      if constexpr (ADDR) { if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; } }\n      continue;\n    }\n#endif\n"
            "    const int st = ADDR ? st_c : (tb + i) % STAGES;\n    const uint32_t kaddr")
    # FQ_PVDEFER=2: no wait<1> before the transpose ...
    s = sub(s, "    if constexpr (PV8 && FLAT && OKC_PVW1) {\n",
            "    if constexpr (PV8 && FLAT && OKC_PVW1 && FQ_PVDEFER != 2) {\n")
    # ... the QK^T wait<0> after it covers PV(i-1) as well: settle o / lacc there too
    s = sub(s, "    wgmma_wait<0>();\n#pragma unroll\n    for (int e = 0; e < 32; ++e) reg_fence(s[e]);\n    if constexpr (PV8) {\n",
            "    wgmma_wait<0>();\n#pragma unroll\n    for (int e = 0; e < 32; ++e) reg_fence(s[e]);\n"
            "    if constexpr (PV8 && FLAT && FQ_PVDEFER == 2) {\n      float* odq = &o[0][0][0];\n#pragma unroll\n"
            "      for (int e = 0; e < 32; ++e) reg_fence(odq[e]);\n#pragma unroll\n      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);\n    }\n"
            "    if constexpr (PV8) {\n")
    # mark 1: QK^T issue + V transpose + QK^T wait + stage release
    s = sub(s, "      if (i >= 1 && lane == 0) mbar_arrive(&S.vte[(i - 1) & 1]);\n    }\n    PROF_MARK(3);\n",
            "      if (i >= 1 && lane == 0) mbar_arrive(&S.vte[(i - 1) & 1]);\n    }\n    FQ_MARK(1);\n    PROF_MARK(3);\n")
    s = sub(s, "    const bool chk = PCHK && !first;", "    const bool chk = PCHK && !first && !FQ_NOEXP && !FQ_NOLOAD;")
    # FQ_NOEXP: P = e4m3(score) in the PK2 pack (the flat kernel's path)
    old_pack = s[s.index("        auto pack2 = [&]() {"):s.index("        pack2();\n")]
    s = s.replace(old_pack, old_pack.replace("ex2(fmaf(", "FQEX(fmaf("))
    s = sub(s, "        auto pack2 = [&]() {",
            "#if FQ_NOEXP\n#define FQEX(x) (x)\n#else\n#define FQEX(x) ex2(x)\n#endif\n        auto pack2 = [&]() {")
    # marks 2 / 3: exponentials + pack + test | V^T fence + warpgroup barrier
    s = sub(s, "        if constexpr (LSYNC) {   // every warp's V^T for this tile written (and visible to the async proxy)\n"
               "          fence_proxy_async();\n          wgsync(wgi);\n        }\n        wgmma_fence();\n",
            "        FQ_MARK(2);\n"
            "        if constexpr (LSYNC) {   // every warp's V^T for this tile written (and visible to the async proxy)\n"
            "          fence_proxy_async();\n          wgsync(wgi);\n        }\n        FQ_MARK(3);\n        wgmma_fence();\n")
    # FQ_PVDEFER: no wait at the tile end in the flat kernel (the next tile's wait retires the PV)
    s = sub(s, "        if constexpr (OKC_PVSPLIT == 1) {   // done before the next tile (no wgmma in flight across the loop edge)\n",
            "        if constexpr (OKC_PVSPLIT == 1 && !(FQ_PVDEFER && FLAT && WS)) {   // done before the next tile (no wgmma in flight across the loop edge)\n")
    # mark 4: PV issue (+ wait) and the loop tail
    s = sub(s, "    PROF_TILE;\n    if (i == 0) DBG(13);\n    if constexpr (F2) {",
            "    FQ_MARK(4);\n    PROF_TILE;\n    if (i == 0) DBG(13);\n    if constexpr (F2) {")
    # dump
    s = sub(s, "  PROF_DUMP;\n  pdl_launch_dependents();\n  if constexpr ((OKC_PVW && !OKC_PROF) || PV8) {",
            "#if FQ_STAMP\n  if constexpr (WS) {\n    if (p.dbg && lane == 0) {\n"
            "      unsigned long long* fq_d = reinterpret_cast<unsigned long long*>(p.dbg) + 65536 +\n"
            "                                 ((unsigned long long)blockIdx.x * (blockDim.x / 32) + warp) * 8;\n"
            "      atomicAdd(fq_d + 0, (unsigned long long)fq_a0); atomicAdd(fq_d + 1, (unsigned long long)fq_a1);\n"
            "      atomicAdd(fq_d + 2, (unsigned long long)fq_a2); atomicAdd(fq_d + 3, (unsigned long long)fq_a3);\n"
            "      atomicAdd(fq_d + 4, (unsigned long long)fq_a4); atomicAdd(fq_d + 5, (unsigned long long)ntiles);\n"
            "      atomicAdd(fq_d + 7, 1ull);\n    }\n  }\n#endif\n"
            "  PROF_DUMP;\n  pdl_launch_dependents();\n  if constexpr ((OKC_PVW && !OKC_PROF) || PV8) {")
    return s


if __name__ == "__main__":
    out = HERE / "lab_fq8.py"
    src = lab_source()
    out.write_text(src)
    print(out, hashlib.md5(src.encode()).hexdigest(), file=sys.stderr)
