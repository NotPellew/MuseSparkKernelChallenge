#!/usr/bin/env python3
"""Stamp lab copy of stack8d (LAB ONLY, never a submission): per-CTA %globaltimer stamps for the lever A falsifier
(fused pooler+router tail at T 1/2/4/8/16) and KernelLab L1 (29zd: K7 moe_fused tail / K8 unpooler landing).

  python3 problems/decode_layer/stack/stamp/make_stamp.py   ->  stamp/cand_s8d_stamp.py

No behaviour change. Device code differs from stack8d only by stamp stores behind SK2_STAMP && dbg / OKC_DEBUG:
- bfp extension: -DSK2_STAMP=1 (its own build name stm2_...), plus sk2_set_stamp(ptr, idx). NOT SK2_DIAG: that
  compiles in all of sk2's diagnostics (preflight: +12..26 regs, new spills in the fused instance, CTAs/SM 2 -> 1).
  - While armed, every launch_sk2 call (host side, so once per launch at capture time) gets its own 16384-word slot
    of the stamp buffer as its dbg pointer: slot = idx++ & 7. One decode call = qkv, o, pr, un = slots 0..3.
    Unarmed (production), dbg stays nullptr, so no stamp store runs.
  - Stamps (tid 0 unless noted): [8192 + 3 cta + 1] entry, [8192 + 3 cta + 2] tid-0 end; [10240 + cta] griddepcontrol.wait returned (tid 0); [11264 + cta] warp 0 main loop done (= trigger).
    Routing warps (fused instance): [12288 + 4 cta] routing verdict known, [+1] np_rtop, [+2] 1 + np_rlast (0 on the
    O1-off / 9..16-token path); [13312 + 4 cta + w] routing warp w's end (they return right after routing).
- MoE tiny / tiny2 builds (T <= 8): -DOKC_DEBUG=1, so the existing DBG(k) stamps go to p.dbg = scratch[3]
  ([cta * 8 + k]: 0 entry, 1 after the wait, 2 / 3 phase A / B end (= trigger), 4 grid barrier exit, 5 CTA exit).
  The driver appends scratch[3]; every other p.dbg use in the MoE module is behind OKC_DEBUG (checked).
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "cand_stack8d.py"
OUT = HERE / "cand_s8d_stamp.py"

PATCHES = [
    ('name=f"rw8e_dl_okc_bf16proj_v86y4_{arch}"', 'name=f"stm2_dl_okc_bf16proj_v86y4_{arch}"'),
    ('extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([f"-DSK2_DELAY_ESC=',
     'extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-DSK2_STAMP=1"] + ([f"-DSK2_DELAY_ESC='),
    ('"sk2_set_o1", "sk2_set_o1f", "sk2_o1_take"],', '"sk2_set_o1", "sk2_set_o1f", "sk2_o1_take", "sk2_set_stamp"],'),
    ('int64_t sk2_o1_take();\n"""', 'int64_t sk2_o1_take();\nint64_t sk2_set_stamp(int64_t ptr, int64_t idx);\n"""'),
    ("'int64_t sk2_o1_take() { return 0; }')",
     "'int64_t sk2_o1_take() { return 0; }\\n'\n                'int64_t sk2_set_stamp(int64_t, int64_t) { return 0; }')"),
    ("  g_o1f_sl = nullptr; g_o1f_s = nullptr; g_o1f_g1 = nullptr; g_o1f_a = nullptr; g_o1f_s1 = nullptr;\n  return n;\n}\n",
     "  g_o1f_sl = nullptr; g_o1f_s = nullptr; g_o1f_g1 = nullptr; g_o1f_a = nullptr; g_o1f_s1 = nullptr;\n  return n;\n}\n"
     "// stamp lab copy: while armed, every sk2 launch gets its own 16384-word dbg slot (idx & 7); SK2_STAMP stores only\n"
     "static unsigned long long* g_stamp_base = nullptr;\n"
     "static int64_t g_stamp_idx = 0;\n"
     "int64_t sk2_set_stamp(int64_t ptr, int64_t idx) {\n"
     "  const int64_t n = g_stamp_idx;\n"
     "  g_stamp_base = reinterpret_cast<unsigned long long*>(ptr); g_stamp_idx = idx;\n"
     "  return n;\n"
     "}\n"),
    ("                       const uint8_t* wsr = nullptr, float* outr = nullptr, float* part = nullptr, int* rcnt = nullptr) {\n"
     "  constexpr int NW = NWR * WSK;\n",
     "                       const uint8_t* wsr = nullptr, float* outr = nullptr, float* part = nullptr, int* rcnt = nullptr) {\n"
     "  if (g_stamp_base != nullptr) dbg = g_stamp_base + (size_t)(g_stamp_idx++ & 7) * 16384;   // stamp lab copy (SK2_STAMP)\n"
     "  constexpr int NW = NWR * WSK;\n"),
    ('  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread: x and the outputs are ours from here\n',
     '  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread: x and the outputs are ours from here\n'
     '  if (SK2_STAMP && dbg != nullptr && tid == 0) dbg[10240 + cta] = gtime();   // stamp: wait returned\n'),
    ('  if (trace && lane == 0) tr[1 + warp] = gtime();   // per consumer warp: main loop done\n',
     '  if (trace && lane == 0) tr[1 + warp] = gtime();   // per consumer warp: main loop done\n'
     '  if (SK2_STAMP && dbg != nullptr && tid == 0) dbg[11264 + cta] = gtime();   // stamp: warp 0 main loop done (= trigger)\n'),
    ('      asm volatile("bar.sync 3, %0;" :: "n"(NP_RRW * 32) : "memory");\n'
     '      if (np_rtop) np_rr_route_warp(outr, rr_bias, __ldg(rr_ls), M, warp - (NW + 1 + NESC), NP_RRW, rr_ids, rr_lids, rr_wts);\n'
     '      } else {   // rw8: O1 off or 9..16 tokens: as v2bw4 (the consumers finalize, verdict on named barrier 2)\n'
     '        asm volatile("bar.sync 2, %0;" :: "n"(NC + NP_RRW * 32) : "memory");\n'
     '        if (np_rtop) np_rr_route_warp(outr, rr_bias, __ldg(rr_ls), M, warp - (NW + 1 + NESC), NP_RRW, rr_ids, rr_lids, rr_wts);\n'
     '      }\n',
     '      asm volatile("bar.sync 3, %0;" :: "n"(NP_RRW * 32) : "memory");\n'
     '      if (SK2_STAMP && dbg != nullptr && tid == (NW + 1 + NESC) * 32) {   // stamp: routing verdict known\n'
     '        dbg[12288 + 4 * cta] = gtime(); dbg[12288 + 4 * cta + 1] = np_rtop; dbg[12288 + 4 * cta + 2] = 1 + np_rlast;\n'
     '      }\n'
     '      if (np_rtop) np_rr_route_warp(outr, rr_bias, __ldg(rr_ls), M, warp - (NW + 1 + NESC), NP_RRW, rr_ids, rr_lids, rr_wts);\n'
     '      if (SK2_STAMP && dbg != nullptr && lane == 0) dbg[13312 + 4 * cta + (warp - (NW + 1 + NESC))] = gtime();   // stamp\n'
     '      } else {   // rw8: O1 off or 9..16 tokens: as v2bw4 (the consumers finalize, verdict on named barrier 2)\n'
     '        asm volatile("bar.sync 2, %0;" :: "n"(NC + NP_RRW * 32) : "memory");\n'
     '        if (SK2_STAMP && dbg != nullptr && tid == (NW + 1 + NESC) * 32) {   // stamp: routing verdict known\n'
     '          dbg[12288 + 4 * cta] = gtime(); dbg[12288 + 4 * cta + 1] = np_rtop; dbg[12288 + 4 * cta + 2] = 0;\n'
     '        }\n'
     '        if (np_rtop) np_rr_route_warp(outr, rr_bias, __ldg(rr_ls), M, warp - (NW + 1 + NESC), NP_RRW, rr_ids, rr_lids, rr_wts);\n'
     '        if (SK2_STAMP && dbg != nullptr && lane == 0) dbg[13312 + 4 * cta + (warp - (NW + 1 + NESC))] = gtime();   // stamp\n'
     '      }\n'),
    ("#ifndef SK2_DIAG\n#define SK2_DIAG 0\n#endif\n",
     "#ifndef SK2_DIAG\n#define SK2_DIAG 0\n#endif\n#ifndef SK2_STAMP\n#define SK2_STAMP 0   // stamp lab copy: per-CTA %globaltimer stores into dbg (nothing else)\n#endif\n"),
    ("  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;\n",
     "  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;\n"
     "  if (SK2_STAMP && dbg != nullptr && tid == 0) dbg[8192 + 3 * cta + 1] = gtime();   // stamp: entry\n"),
    ("  if ((dgv & 32) && dbg != nullptr && tid == 0) {   // every CTA: SM id, start and end time\n",
     "  if (SK2_STAMP && dbg != nullptr && tid == 0) dbg[8192 + 3 * cta + 2] = gtime();   // stamp: tid-0 end\n"
     "  if ((dgv & 32) && dbg != nullptr && tid == 0) {   // every CTA: SM id, start and end time\n"),
    ("MOE_MID_MAX_M = 16\n",
     "MOE_MID_MAX_M = 16\n"
     "MOE_TINY_DEFINES = MOE_TINY_DEFINES + (\"-DOKC_DEBUG=1\",)    # stamp lab copy: K7 DBG(k) stamps into scratch[3]\n"
     "MOE_TINY2_DEFINES = MOE_TINY2_DEFINES + (\"-DOKC_DEBUG=1\",)\n"),
]


S9_ROUTE_OLD = (
    '      asm volatile("bar.sync 3, %0;" :: "n"(NP_RRW * 32) : "memory");\n'
    '      np_s9_route(outr, rr_bias, rr_ls, M, warp - (NW + 1 + NESC), cta, np_rtop, np_qold, rcnt, rr_ids, rr_lids, rr_wts);   // stack9\n'
    '      } else {   // rw8: O1 off or 9..16 tokens: as v2bw4 (the consumers finalize, verdict on named barrier 2)\n'
    '        asm volatile("bar.sync 2, %0;" :: "n"(NC + NP_RRW * 32) : "memory");\n'
    '        np_s9_route(outr, rr_bias, rr_ls, M, warp - (NW + 1 + NESC), cta, np_rtop, np_qold, rcnt, rr_ids, rr_lids, rr_wts);   // stack9\n'
    '      }\n')
S9_FLAG = "np_rtop | ((M > 1 && rr_ids != nullptr && cta >= 1 && cta < M) ? 2 : 0)"   # bit 0 top CTA, bit 1 A2 waiter
S9_ROUTE_NEW = (
    '      asm volatile("bar.sync 3, %0;" :: "n"(NP_RRW * 32) : "memory");\n'
    '      if (SK2_STAMP && dbg != nullptr && tid == (NW + 1 + NESC) * 32) {   // stamp: routing verdict known\n'
    f'        dbg[12288 + 4 * cta] = gtime(); dbg[12288 + 4 * cta + 1] = {S9_FLAG}; dbg[12288 + 4 * cta + 2] = 1 + np_rlast;\n'
    '      }\n'
    '      np_s9_route(outr, rr_bias, rr_ls, M, warp - (NW + 1 + NESC), cta, np_rtop, np_qold, rcnt, rr_ids, rr_lids, rr_wts);   // stack9\n'
    '      if (SK2_STAMP && dbg != nullptr && lane == 0) dbg[13312 + 4 * cta + (warp - (NW + 1 + NESC))] = gtime();   // stamp\n'
    '      } else {   // rw8: O1 off or 9..16 tokens: as v2bw4 (the consumers finalize, verdict on named barrier 2)\n'
    '        asm volatile("bar.sync 2, %0;" :: "n"(NC + NP_RRW * 32) : "memory");\n'
    '        if (SK2_STAMP && dbg != nullptr && tid == (NW + 1 + NESC) * 32) {   // stamp: routing verdict known\n'
    f'          dbg[12288 + 4 * cta] = gtime(); dbg[12288 + 4 * cta + 1] = {S9_FLAG}; dbg[12288 + 4 * cta + 2] = 0;\n'
    '        }\n'
    '        np_s9_route(outr, rr_bias, rr_ls, M, warp - (NW + 1 + NESC), cta, np_rtop, np_qold, rcnt, rr_ids, rr_lids, rr_wts);   // stack9\n'
    '        if (SK2_STAMP && dbg != nullptr && lane == 0) dbg[13312 + 4 * cta + (warp - (NW + 1 + NESC))] = gtime();   // stamp\n'
    '      }\n')


def main():
    import sys
    base = sys.argv[1] if len(sys.argv) > 1 else "s8d"   # s8d -> cand_s8d_stamp.py (as reviewed) | s9 -> cand_s9_stamp.py
    src = SRC if base == "s8d" else HERE.parent / "stack9" / "cand_stack9.py"
    out = OUT if base == "s8d" else HERE / "cand_s9_stamp.py"
    patches = list(PATCHES)
    if base == "s9":
        patches = [(o, n) for o, n in patches if "if (np_rtop) np_rr_route_warp" not in o]
        patches = [(o.replace("rw8e_dl_okc", "s9b_dl_okc"), n.replace("stm2_dl_okc", "st9_dl_okc")) for o, n in patches]
        patches.append((S9_ROUTE_OLD, S9_ROUTE_NEW))
    s = src.read_text()
    lines = s.split("\n", 1)
    assert lines[0].startswith("# okc: problem=muse_decode_layer"), lines[0]
    s = lines[0] + f"\n# STAMP LAB COPY of {src.name} (problems/decode_layer/stack/stamp/make_stamp.py): never submit\n" + lines[1]
    for old, new in patches:
        n = s.count(old)
        assert n == 1, (n, old[:90])
        s = s.replace(old, new)
    out.write_text(s)
    print(f"wrote {out} ({len(patches)} patches)")

if __name__ == "__main__":
    main()
