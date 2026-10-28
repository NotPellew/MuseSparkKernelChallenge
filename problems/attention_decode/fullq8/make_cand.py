#!/usr/bin/env python3
"""cand_fq8_pvd.py = hard3 (vjeux Apache-2.0 + K2) + ONE change in the flat q_len 8 kernel (attn_kernel<8, true>):

  OKC_PVDEFER: the PV wgmma of tile i stays in flight across the tile edge. hard3 waits for it at the end of tile i
  (OKC_PVSPLIT 1). Here the wait<0> that already follows tile i+1's QK^T issue and V transpose retires PV(i) together
  with QK(i+1); o / lacc are settled there (register fences), before anything reads or rescales them. The PV
  latency then overlaps the loop tail, the stage wait, the QK^T issue and the transpose of the next tile.
  Safety: V^T is double-buffered (PV(i) reads buffer i & 1, tile i+1 transposes into the other one); P (pa) is
  rewritten only after that wait; the post-loop wait<0> (unchanged) retires the last PV. Fences unchanged.
  Every other kernel (q_len 1, per-request, sliding) is compiled from unchanged source.
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_lab import BASE, BASE_MD5, sub  # noqa: E402

NAME = "okc_attn_fq8pvd"


def cand_source():
    s = BASE.read_text()
    if hashlib.md5(s.encode()).hexdigest() != BASE_MD5:
        raise SystemExit("hard3 md5 changed")
    s = sub(s, "# Not the review file cand_vj_hard.py. Do not edit that file.\n",
            "# Not the review file cand_vj_hard.py. Do not edit that file.\n"
            "# fullq8 (NotPellew, problems/attention_decode/fullq8/make_cand.py): hard3 + OKC_PVDEFER in the flat\n"
            "#   q_len 8 kernel only: the PV wgmma stays in flight across the tile edge (retired by the next tile's\n"
            "#   post-transpose wgmma wait) instead of a wait at the tile end. load_inline name " + NAME + ".\n")
    s = sub(s, 'name=f"okc_attn_v298h3{tag}_{arch}"', 'name=f"' + NAME + '{tag}_{arch}"')
    s = sub(s, "#ifndef OKC_NOXCH1\n",
            "#ifndef OKC_PVDEFER\n"
            "#define OKC_PVDEFER 1   // flat q_len 8 (NotPellew fullq8): PV wgmma retired by the next tile's post-transpose wait,\n"
            "                        // not at the tile end (its latency overlaps the stage wait, QK^T issue and V transpose)\n"
            "#endif\n#ifndef OKC_NOXCH1\n")
    s = sub(s, "  constexpr bool PVSPLIT = OKC_PVSPLIT && !S2 && !F2 && PV8 && !PTR && !OKC_PROF;\n",
            "  constexpr bool PVSPLIT = OKC_PVSPLIT && !S2 && !F2 && PV8 && !PTR && !OKC_PROF;\n"
            "  // OKC_PVDEFER (flat producer mode): no PV wait at the tile end; the wait<0> after the next tile's transpose retires it\n"
            "  constexpr bool DEFER = OKC_PVDEFER && FLAT && WS && PV8 && PVSPLIT && OKC_PVSPLIT == 1;\n")
    s = sub(s, "    if constexpr (PV8 && FLAT && OKC_PVW1) {\n", "    if constexpr (PV8 && FLAT && OKC_PVW1 && !DEFER) {\n")
    s = sub(s, "    wgmma_wait<0>();\n#pragma unroll\n    for (int e = 0; e < 32; ++e) reg_fence(s[e]);\n    if constexpr (PV8) {\n",
            "    wgmma_wait<0>();\n#pragma unroll\n    for (int e = 0; e < 32; ++e) reg_fence(s[e]);\n"
            "    if constexpr (DEFER) {   // (OKC_PVDEFER) the previous tile's PV is retired too: o / lacc settled\n"
            "      float* odq = &o[0][0][0];\n#pragma unroll\n"
            "      for (int e = 0; e < 32; ++e) reg_fence(odq[e]);\n#pragma unroll\n      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);\n    }\n"
            "    if constexpr (PV8) {\n")
    s = sub(s, "        if constexpr (OKC_PVSPLIT == 1) {   // done before the next tile (no wgmma in flight across the loop edge)\n",
            "        if constexpr (OKC_PVSPLIT == 1 && !DEFER) {   // done before the next tile (no wgmma in flight across the loop edge)\n")
    return s


def cand_pf_source(d):
    """hard3 + OKC_PFD8 = d: the flat q_len 8 producer loads each tile's page indices d tiles ahead (hard3: 1)."""
    s = BASE.read_text()
    if hashlib.md5(s.encode()).hexdigest() != BASE_MD5:
        raise SystemExit("hard3 md5 changed")
    name = f"okc_attn_fq8pf{d}"
    s = sub(s, "# Not the review file cand_vj_hard.py. Do not edit that file.\n",
            "# Not the review file cand_vj_hard.py. Do not edit that file.\n"
            "# fullq8 (NotPellew, problems/attention_decode/fullq8/make_cand.py): hard3 + OKC_PFD8 in the flat q_len 8\n"
            "#   kernel's producer only: page indices loaded OKC_PFD8 tiles ahead in registers (hard3: 1 tile; ncu showed\n"
            "#   the producer waiting on that load). load_inline name " + name + ".\n")
    s = sub(s, 'name=f"okc_attn_v298h3{tag}_{arch}"', 'name=f"' + name + '{tag}_{arch}"')
    s = sub(s, "#ifndef OKC_NOXCH1\n",
            "#ifndef OKC_PFD8\n"
            f"#define OKC_PFD8 {d}      // flat q_len 8 producer (NotPellew fullq8): page indices this many tiles ahead (1..3; hard3 1)\n"
            "#endif\n#ifndef OKC_NOXCH1\n")
    s = sub(s, "      if constexpr (!TMAPG_ON) load_pages(0, pg);\n",
            "      if constexpr (!TMAPG_ON) load_pages(0, pg);\n"
            "      // OKC_PFD8: the flat q_len 8 producer keeps PFD tiles of page indices in flight (registers; the load of\n"
            "      // tile x + PFD issues at tile x, so its latency hides behind PFD tiles of copy issue / stage waits)\n"
            "      constexpr int PFD = (L == 8) ? OKC_PFD8 : 1;\n"
            "      static_assert(PFD >= 1 && PFD <= 3, \"OKC_PFD8: 1..3\");\n"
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
    return s


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "pvd"
    if which == "pvd":
        out, src = HERE / "cand_fq8_pvd.py", cand_source()
    else:   # pf2 / pf3
        out, src = HERE / f"cand_fq8_{which}.py", cand_pf_source(int(which[2:]))
    out.write_text(src)
    print(out, hashlib.md5(src.encode()).hexdigest(), file=sys.stderr)
