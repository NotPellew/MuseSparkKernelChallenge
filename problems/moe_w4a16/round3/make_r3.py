#!/usr/bin/env python3
"""MoE round 3 (Opus, 2026-10-29): falsifier probe files for dev/research/moe_ideas_2026-10-29/Opus.md ideas 1 and 2.
Measurement only, never a submission. Generated from round 2's stamp probe stp_c1b.py (make_stp.py, md5 asserted;
= c1b 832a2eae + dormant OKC_FPT / OKC_FPNOMATH / OKC_FPNOFIN / OKC_STP), all asserted string edits:

  r3_c1b.py   the probe file (extension prefix okc_moe_w4a16_r3_). Two more dormant macros, both 0 by default, so its
              default builds' device code is stp_c1b's (= c1b's):
    OKC_SKSM=1  idea 1's enabling fix (host side only): a WS tiny build (TINY / TINY2 / MID) reserves only its skinny
                ring as dynamic smem, not max(skinny ring, never-used fat ring). With OKC_NW=16 the cross-warp partial
                buffer doubles and the old budget (~231 KB) exceeds the 227 KB block limit: the cooperative launch then
                fails ("too many blocks"; seen on sm_120). The WS tiny builds trap on fat units (nF > 0) and FAST1 /
                the WS ring use slots < OKC_NS only, so nothing reads past the ring.
    OKC_STP=1 (existing) now also writes, in the WS skinny ring (compute warp 0 lane 0, write-only, free slots):
                21 / 23  phase A / B: landed stamp of the LAST segment-0 unit (i == n0 - 1)      (TG builds, OKC_UR)
                22 / 24  phase A / B: landed stamp of the SECOND segment-1 unit (i == n0 + 1)    (TG builds)
                         -> the TG segment switch (x / inter reload + B-entry spin) sits inside [21, 22] / [23, 24]
                25 / 26  phase A / B: job entries (count)            28 / 29  phase A / B: units (count)
                30 / 31  phase A / B: segment-0 units n0 (count, TG builds)
                27       WS helper: its segment-0 A credit done (q == nA0 - 1, TG builds)
  r3_nw16.py  r3_c1b.py with TINY / TINY2 / MID at OKC_NW=16 + OKC_SKSM=1 (kernel_fn path: preflight + the ncu line);
              its build tuples equal r3_run.py's V1w arms, so the modules are shared.
  r3_tg.py    r3_c1b.py with OKC_UR=1 added to TINY2 / MID (TG at bs 8 / 16; preflight only).

  python3 problems/moe_w4a16/round3/make_r3.py      (writes the three files next to this one, prints md5s)
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(ROOT, "problems", "moe_w4a16", "round2", "stp_c1b.py")
STP_MD5 = "bd1ed7c17a7eb0625e504eb8225b95e8"


def rep(t, old, new, n=1):
    c = t.count(old)
    assert c == n, (c, n, old[:100])
    return t.replace(old, new)


def probe(t):
    t = rep(t, "okc_moe_w4a16_r2s_", "okc_moe_w4a16_r3_", n=2)
    t = rep(t, "#ifndef OKC_STP\n",
            "#ifndef OKC_SKSM\n#define OKC_SKSM 0  // round 3: WS tiny builds reserve only the skinny ring as dynamic smem\n#endif\n"
            "#if OKC_SKSM && !(OKC_TINY && OKC_WS)\n#error \"OKC_SKSM: WS tiny builds (TINY / TINY2 / MID) only\"\n#endif\n"
            "#ifndef OKC_STP\n")
    t = rep(t, "  return base + (xa > xb ? xa : xb);\n}\n",
            "#if OKC_SKSM && OKC_TINY && OKC_WS\n  (void)xb;\n"
            "  return base + xa;  // round 3 (OKC_SKSM): the WS tiny builds never run fat units (nF > 0 traps) -> only the ring\n"
            "#endif\n  return base + (xa > xb ? xa : xb);\n}\n")
    # WS skinny ring (TINY / TINY2 / MID): region from the TG forward declaration to ws_helper (as make_stp.py)
    i = t.index("#if OKC_UR\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, unsigned char* ring);\n")
    j = t.index("__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring)")
    r = t[i:j]
    r = rep(r, "  int stp_nj = 0;\n#endif\n", "  int stp_nj = 0;\n  int stp_je = 0;  // round 3: job entries in this phase\n#endif\n")
    r = rep(r, "      curj = j;\n", "      curj = j;\n#if OKC_STP\n      ++stp_je;\n#endif\n")
    r = rep(r, "      if (i == nU - 1) p.dbg[blockIdx.x * STP_W + (PB ? 13 : 9)] = stp_m1;\n    }\n#endif\n",
            "      if (i == nU - 1) p.dbg[blockIdx.x * STP_W + (PB ? 13 : 9)] = stp_m1;\n"
            "#if OKC_UR\n"
            "      if (i == UR_N0 - 1) p.dbg[blockIdx.x * STP_W + (PB ? 23 : 21)] = stp_m1;  // round 3: last segment-0 unit landed\n"
            "      if (i == UR_N0 + 1) p.dbg[blockIdx.x * STP_W + (PB ? 24 : 22)] = stp_m1;  // round 3: second segment-1 unit landed\n"
            "#endif\n    }\n#endif\n")
    r = rep(r, "    if (PB) { p.dbg[blockIdx.x * STP_W + 14] = stp_ws; p.dbg[blockIdx.x * STP_W + 15] = (unsigned long long)stp_nj; }\n  }\n#endif\n",
            "    if (PB) { p.dbg[blockIdx.x * STP_W + 14] = stp_ws; p.dbg[blockIdx.x * STP_W + 15] = (unsigned long long)stp_nj; }\n"
            "    p.dbg[blockIdx.x * STP_W + (PB ? 26 : 25)] = (unsigned long long)stp_je;  // round 3: job entries\n"
            "    p.dbg[blockIdx.x * STP_W + (PB ? 29 : 28)] = (unsigned long long)nU;      // round 3: units\n"
            "#if OKC_UR\n    p.dbg[blockIdx.x * STP_W + (PB ? 31 : 30)] = (unsigned long long)n0;  // round 3: segment-0 units\n#endif\n"
            "  }\n#endif\n")
    t = t[:i] + r + t[j:]
    t = rep(t, "#if OKC_STP\n      if (q == nA - 1 && lane == 0) STP(17);\n#endif\n",
            "#if OKC_STP\n      if (q == nA - 1 && lane == 0) STP(17);\n#endif\n"
            "#if OKC_STP && OKC_UR\n      if (q == nA0 - 1 && lane == 0) STP(27);  // round 3: segment-0 A credit done\n#endif\n")
    first, rest = t.split("\n", 1)
    rest = rep(rest, "# ROUND 2 STAMP PROBE COPY (problems/moe_w4a16/round2/make_stp.py, base fp_c1b.py 75e58aaf): + dormant OKC_STP write-only stamps. Measurement only, never a submission.\n",
               "# ROUND 3 PROBE COPY (problems/moe_w4a16/round3/make_r3.py, base round2/stp_c1b.py " + STP_MD5[:8]
               + "): + dormant OKC_SKSM and round-3 stamp slots. Measurement only, never a submission.\n")
    return first + "\n" + rest


def variant(t, tag, code):
    t = rep(t, "\nDIAG = False", "\n" + code + "\nDIAG = False")
    return rep(t, "# ROUND 3 PROBE COPY (", f"# ROUND 3 PROBE COPY, VARIANT {tag} (")


NW16 = ("# round 3 variant (make_r3.py): idea 1 = 16 compute warps in the WS tiny builds + the skinny-only smem budget\n"
        "def _r3_nw16(d):\n"
        "    assert d.count(\"-DOKC_NW=8\") == 1\n"
        "    return tuple(\"-DOKC_NW=16\" if x == \"-DOKC_NW=8\" else x for x in d) + (\"-DOKC_SKSM=1\",)\n"
        "TINY_DEFINES, TINY2_DEFINES, MID_DEFINES = _r3_nw16(TINY_DEFINES), _r3_nw16(TINY2_DEFINES), _r3_nw16(MID_DEFINES)")
TG = ("# round 3 variant (make_r3.py): idea 2 first read = TG (OKC_UR, existing code) also in TINY2 / MID\n"
      "TINY2_DEFINES, MID_DEFINES = tuple(TINY2_DEFINES) + (\"-DOKC_UR=1\",), tuple(MID_DEFINES) + (\"-DOKC_UR=1\",)")


def main():
    raw = open(SRC, "rb").read()
    assert hashlib.md5(raw).hexdigest() == STP_MD5, "round2/stp_c1b.py changed"
    t = probe(raw.decode())
    outs = {"r3_c1b.py": t, "r3_nw16.py": variant(t, "NW16", NW16), "r3_tg.py": variant(t, "TG", TG)}
    for name, text in outs.items():
        p = os.path.join(HERE, name)
        open(p, "w", encoding="utf-8").write(text)
        print("wrote", os.path.relpath(p, ROOT), hashlib.md5(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
