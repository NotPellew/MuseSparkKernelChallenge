#!/usr/bin/env python3
"""Generate cand_hard2b_c64.py from cand_hard2b_c.py: the same compliant file with the attention P.V MMA as
m64n64k32 instead of m64n72k32 (NP-C9). After NP-C1 the ones-row columns 64..71 are never read, so this only drops
dead tensor work (-6 % of the per-tile MMA N extent: QK 2 x 128 + PV 4 x 72 -> 4 x 64) and frees 4 accumulator
registers per consumer thread (the asm fences no longer pin o[32..35]). The V^T stage keeps its 72-row layout (the
staging kernels are unchanged); an N = 64 descriptor reads its first 8 row groups. Run from the repository root:

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python problems/prefill_layer/finalpush_20261102/make_hard2b_c64.py
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "cand_hard2b_c.py")
SRC_MD5 = "485b9d33965834a298e871590239a27d"
OUT = os.path.join(HERE, "cand_hard2b_c64.py")

src = open(SRC, encoding="utf-8").read()
assert hashlib.md5(src.encode()).hexdigest() == SRC_MD5, "input is not the pinned cand_hard2b_c.py"
out = src
EDITS = []


def rep(tag, old, new, n=1):
    global out
    c = out.count(old)
    if c != n:
        sys.exit(f"[{tag}] expected {n} occurrence(s), found {c}:\n{old[:300]}")
    out = out.replace(old, new)
    EDITS.append((tag, n))


rep("HDR",
    "#   BF16 round trips use one paired cvt.rn.bf16x2.f32",
    "#   NP-C9  (c64 only, from cand_hard2b_c.py md5 485b9d33 by make_hard2b_c64.py) the attention P.V MMA is\n"
    "#          m64n64k32: the unread ones-row columns are no longer computed; o[32..35] are dead.\n"
    "#   BF16 round trips use one paired cvt.rn.bf16x2.f32")
rep("NP-C9 state comment",
    "  float o[36];  // columns 0..63: O; columns 64..71 (ones row of V) are still computed but never read (NP-C1)\n",
    "  float o[36];  // columns 0..63: O; o[32..35] are dead since the P.V MMA is N = 64 (NP-C9)\n")
# attn_step (variant 8): rescale only the live accumulators, N = 64 MMA, fences on the live accumulators
rep("NP-C9 attn_step rescale",
    "  if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {  // the running max rarely moves after a few tiles\n"
    "#pragma unroll\n"
    "    for (int jj = 0; jj < 9; ++jj) {\n",
    "  if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {  // the running max rarely moves after a few tiles\n"
    "#pragma unroll\n"
    "    for (int jj = 0; jj < 8; ++jj) {  // NP-C9: o[0..31] only\n")
rep("NP-C9 attn_step pv",
    "  fence_f<36>(st.o);\n"
    "  wg_fence();\n"
    "#pragma unroll\n"
    "  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(st.o, pa[cc], dv + 2 * cc, 1);\n"
    "  wg_commit();\n"
    "  fence_f<36>(st.o);\n",
    "  fence_f<32>(st.o);\n"
    "  wg_fence();\n"
    "#pragma unroll\n"
    "  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n64(st.o, pa[cc], dv + 2 * cc, 1);  // NP-C9\n"
    "  wg_commit();\n"
    "  fence_f<32>(st.o);\n")
# issue_pv (variant 43)
rep("NP-C9 issue_pv",
    "  fence_f<36>(o);\n"
    "  wg_fence();\n"
    "#pragma unroll\n"
    "#if ATTN_TRIM & 4\n"
    "  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72_c<1>(o, pa[cc], dv + 2 * cc);\n"
    "#else\n"
    "  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n72(o, pa[cc], dv + 2 * cc, 1);\n"
    "#endif\n"
    "  wg_commit();\n"
    "  fence_f<36>(o);\n",
    "  fence_f<32>(o);\n"
    "  wg_fence();\n"
    "#if ATTN_TRIM & 4\n"
    "#error \"hard2b_c64 NP-C9: no immediate-scale N = 64 P.V helper\"\n"
    "#endif\n"
    "#pragma unroll\n"
    "  for (int cc = 0; cc < 4; ++cc) wgmma_fp8_rs_n64(o, pa[cc], dv + 2 * cc, 1);  // NP-C9\n"
    "  wg_commit();\n"
    "  fence_f<32>(o);\n")
rep("NP-C9 rescale_o",
    "DEVI void rescale_o(AttnState& st, float scA, float scB) {\n"
    "  if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {\n"
    "#pragma unroll\n"
    "    for (int jj = 0; jj < 9; ++jj) {\n",
    "DEVI void rescale_o(AttnState& st, float scA, float scB) {\n"
    "  if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {\n"
    "#pragma unroll\n"
    "    for (int jj = 0; jj < 8; ++jj) {  // NP-C9: o[0..31] only\n")
rep("NP-C9 pipe_step fence",
    "  fence_u<16>(&pin[0][0]);\n"
    "  fence_f<36>(st.o);\n"
    "  release_stage(cx, sp);\n"
    "  rescale_o(st, scA, scB);\n",
    "  fence_u<16>(&pin[0][0]);\n"
    "  fence_f<32>(st.o);  // NP-C9\n"
    "  release_stage(cx, sp);\n"
    "  rescale_o(st, scA, scB);\n", n=3)  # pipe_step (v43) + the uninstantiated early-QK / PIPE2 steps
rep("NP-C9 pipe_last fence",
    "  fence_u<16>(&pin[0][0]);\n"
    "  fence_f<36>(st.o);\n"
    "  release_stage(cx, sl);\n",
    "  fence_u<16>(&pin[0][0]);\n"
    "  fence_f<32>(st.o);  // NP-C9\n"
    "  release_stage(cx, sl);\n")
# sm_80 emulation of the same P.V (local tests): 64 columns
rep("NP-C9 emulation",
    "  named_bar_sync(2 + cx.wg, 128);\n"
    "#pragma unroll 1\n"
    "  for (int jj = 0; jj < 9; ++jj) {\n",
    "  named_bar_sync(2 + cx.wg, 128);\n"
    "#pragma unroll 1\n"
    "  for (int jj = 0; jj < 8; ++jj) {  // NP-C9\n", n=2)

assert out.splitlines()[0] == "# okc: problem=muse_prefill_layer"
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write(out)
print("wrote", os.path.basename(OUT), "md5", hashlib.md5(out.encode()).hexdigest(), "bytes", len(out.encode()))
for tag, n in EDITS:
    print(f"  {tag}: {n}")
