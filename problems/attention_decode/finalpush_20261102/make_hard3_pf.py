"""Generate cand_hard3_pf.py from cand_hard3_p.py: the same BF16 boundaries, cheaper code (team NotPellew, 2026-11-02).

Every output value is bit-identical to hard3_p by construction (argument per edit below, NOTES.md). The edits only
change HOW the RN-even FP32 -> BF16 -> FP32 round trips are issued:
  PF1  pairs: one cvt.rn.bf16x2.f32 (F2FP.BF16.F32.PACK_AB) rounds two values; per element it is the same RN-even
       rounding as cvt.rn.bf16.f32 (both PTX cvt.rn, NaN -> canonical NaN), so half the conversion instructions.
  PF2  F4 (after RoPE) only when RoPE ran: without RoPE the value is already the BF16 result of F3, and rounding a
       BF16-representable float to BF16 returns it unchanged (canonical NaN stays canonical NaN). Exact.
  PF3  F5 writer: the per-byte to_e4m3 calls become e4m3x4f (two cvt.rn.satfinite.e4m3x2.f32 per 4 values, x0 in the
       low byte), the same per-element conversion to_e4m3 issues with a zero partner.
  PF4  F6 pr8 sites: the same per-element BF16 rounding, issued in pairs (PF1); the ss sums keep their order.
Run:  python3 -I problems/attention_decode/finalpush_20261102/make_hard3_pf.py
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "cand_hard3_p.py")
BASE_MD5 = "3c4fdc5ad30fb83d3f01d82902059f77"
OUT = os.path.join(HERE, "cand_hard3_pf.py")

HDR_ANCHOR = "# Nothing else changes: no tuning, plan, split, launch or kernel-structure edit.\n"
HDR = HDR_ANCHOR + '''# ---- hard3_pf (make_hard3_pf.py from hard3_p md5 3c4fdc5a): same BF16 boundaries, bit-identical values, cheaper code:
#   PF1 BF16 round trips in pairs (one cvt.rn.bf16x2.f32 per two values); PF2 the post-RoPE rounding only when RoPE
#   ran (idempotent otherwise); PF3 the K / V writer converts with e4m3x4f; PF4 the pr8 output sites in pairs.
#   load_inline name okc_attn_v298h3pf.
'''

EDITS = [
    (HDR_ANCHOR, HDR),
    # helper
    ("__device__ __forceinline__ float qk_bf16_rn(float x) {\n"
     "  return __bfloat162float(__float2bfloat16_rn(x));\n"
     "}\n",
     "__device__ __forceinline__ float qk_bf16_rn(float x) {\n"
     "  return __bfloat162float(__float2bfloat16_rn(x));\n"
     "}\n"
     "// NotPellew PF1: qk_bf16_rn on two values with ONE cvt.rn.bf16x2.f32 (F2FP.BF16.F32.PACK_AB). Per element this is\n"
     "// the same RN-even rounding as cvt.rn.bf16.f32, so the values are bit-identical; half the conversion instructions.\n"
     "__device__ __forceinline__ void qk_bf16_rn2(float& a, float& b) {\n"
     "  const float2 f = __bfloat1622float2(__floats2bfloat162_rn(a, b));\n"
     "  a = f.x;\n"
     "  b = f.y;\n"
     "}\n"),
    # QP16 pass: F3 in pairs, F4 only after RoPE, in pairs
    ("      for (int e = 0; e < 16; ++e) x[e] = qk_bf16_rn(x[e] * r);\n"
     "      if (p.rope) {\n"
     "#pragma unroll\n"
     "        for (int e = 0; e < 8; ++e) {\n"
     "          const int i = q4 * 8 + e;\n"
     "          const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];\n"
     "          const float a0 = x[2 * e], a1 = x[2 * e + 1];\n"
     "          x[2 * e] = a0 * c - a1 * sn;\n"
     "          x[2 * e + 1] = a0 * sn + a1 * c;\n"
     "        }\n"
     "      }\n"
     "      // BF16B_QK: completed RoPE/no-RoPE value before scale, FP8 or HALF.\n"
     "#pragma unroll\n"
     "      for (int e = 0; e < 16; ++e) x[e] = qk_bf16_rn(x[e]);\n",
     "      for (int e = 0; e < 16; ++e) x[e] *= r;\n"
     "#pragma unroll\n"
     "      for (int e = 0; e < 8; ++e) qk_bf16_rn2(x[2 * e], x[2 * e + 1]);   // F3 (PF1)\n"
     "      if (p.rope) {\n"
     "#pragma unroll\n"
     "        for (int e = 0; e < 8; ++e) {\n"
     "          const int i = q4 * 8 + e;\n"
     "          const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];\n"
     "          const float a0 = x[2 * e], a1 = x[2 * e + 1];\n"
     "          x[2 * e] = a0 * c - a1 * sn;\n"
     "          x[2 * e + 1] = a0 * sn + a1 * c;\n"
     "          qk_bf16_rn2(x[2 * e], x[2 * e + 1]);   // F4 (PF1, PF2: no-RoPE values are already BF16)\n"
     "        }\n"
     "      }\n"),
    # generic pass
    ("    for (int e = 0; e < 8; ++e) x[e] = qk_bf16_rn(x[e] * r);\n"
     "    if (p.rope) {\n"
     "#pragma unroll\n"
     "      for (int e = 0; e < 4; ++e) {\n"
     "        const int i = partL * 4 + e;\n"
     "        const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];\n"
     "        const float a0 = x[2 * e], a1 = x[2 * e + 1];\n"
     "        x[2 * e] = a0 * c - a1 * sn;\n"
     "        x[2 * e + 1] = a0 * sn + a1 * c;\n"
     "      }\n"
     "    }\n"
     "    // BF16B_QK: completed RoPE/no-RoPE value before scale, FP8 or HALF.\n"
     "#pragma unroll\n"
     "    for (int e = 0; e < 8; ++e) x[e] = qk_bf16_rn(x[e]);\n",
     "    for (int e = 0; e < 8; ++e) x[e] *= r;\n"
     "#pragma unroll\n"
     "    for (int e = 0; e < 4; ++e) qk_bf16_rn2(x[2 * e], x[2 * e + 1]);   // F3 (PF1)\n"
     "    if (p.rope) {\n"
     "#pragma unroll\n"
     "      for (int e = 0; e < 4; ++e) {\n"
     "        const int i = partL * 4 + e;\n"
     "        const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];\n"
     "        const float a0 = x[2 * e], a1 = x[2 * e + 1];\n"
     "        x[2 * e] = a0 * c - a1 * sn;\n"
     "        x[2 * e + 1] = a0 * sn + a1 * c;\n"
     "        qk_bf16_rn2(x[2 * e], x[2 * e + 1]);   // F4 (PF1, PF2)\n"
     "      }\n"
     "    }\n"),
    # new K
    ("        for (int e = 0; e < 8; ++e) x[e] = qk_bf16_rn(x[e] * r);\n"
     "        if (p.rope && live) {\n"
     "#pragma unroll\n"
     "          for (int e = 0; e < 4; ++e) {\n"
     "            const int i = partL * 4 + e;\n"
     "            const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];\n"
     "            const float a0 = x[2 * e], a1 = x[2 * e + 1];\n"
     "            x[2 * e] = a0 * c - a1 * sn;\n"
     "            x[2 * e + 1] = a0 * sn + a1 * c;\n"
     "          }\n"
     "        }\n"
     "        // BF16B_QK: completed RoPE/no-RoPE value before scale, FP8 or HALF.\n"
     "#pragma unroll\n"
     "        for (int e = 0; e < 8; ++e) x[e] = qk_bf16_rn(x[e]);\n",
     "        for (int e = 0; e < 8; ++e) x[e] *= r;\n"
     "#pragma unroll\n"
     "        for (int e = 0; e < 4; ++e) qk_bf16_rn2(x[2 * e], x[2 * e + 1]);   // F3 (PF1)\n"
     "        if (p.rope && live) {\n"
     "#pragma unroll\n"
     "          for (int e = 0; e < 4; ++e) {\n"
     "            const int i = partL * 4 + e;\n"
     "            const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];\n"
     "            const float a0 = x[2 * e], a1 = x[2 * e + 1];\n"
     "            x[2 * e] = a0 * c - a1 * sn;\n"
     "            x[2 * e + 1] = a0 * sn + a1 * c;\n"
     "            qk_bf16_rn2(x[2 * e], x[2 * e + 1]);   // F4 (PF1, PF2; rows that are not live are never written)\n"
     "          }\n"
     "        }\n"),
    # F5 writer
    ("        uint32_t w0 = 0, w1 = 0;\n"
     "#pragma unroll\n"
     "        for (int e = 0; e < 4; ++e) {\n"
     "          w0 |= (uint32_t)to_e4m3(qk_bf16_rn(x[e] * sc)) << (8 * e);\n"
     "          w1 |= (uint32_t)to_e4m3(qk_bf16_rn(x[4 + e] * sc)) << (8 * e);\n"
     "        }\n",
     "        float y[8];\n"
     "#pragma unroll\n"
     "        for (int e = 0; e < 8; ++e) y[e] = x[e] * sc;\n"
     "#pragma unroll\n"
     "        for (int e = 0; e < 4; ++e) qk_bf16_rn2(y[2 * e], y[2 * e + 1]);   // F5 (PF1)\n"
     "        const uint32_t w0 = e4m3x4f(y[0], y[1], y[2], y[3]), w1 = e4m3x4f(y[4], y[5], y[6], y[7]);   // PF3\n"),
    # F6 sites
    ("      float y[4] = {pr8(a.x * inv), pr8(a.y * inv), pr8(a.z * inv), pr8(a.w * inv)};\n",
     "      float y[4] = {a.x * inv, a.y * inv, a.z * inv, a.w * inv};\n"
     "      qk_bf16_rn2(y[0], y[1]);   // F6 = pr8 (PF4)\n"
     "      qk_bf16_rn2(y[2], y[3]);\n"),
    ("      float y[8] = {pr8(xa[u].x * inv), pr8(xa[u].y * inv), pr8(xa[u].z * inv), pr8(xa[u].w * inv),\n"
     "                    pr8(xb[u].x * inv), pr8(xb[u].y * inv), pr8(xb[u].z * inv), pr8(xb[u].w * inv)};\n",
     "      float y[8] = {xa[u].x * inv, xa[u].y * inv, xa[u].z * inv, xa[u].w * inv,\n"
     "                    xb[u].x * inv, xb[u].y * inv, xb[u].z * inv, xb[u].w * inv};\n"
     "#pragma unroll\n"
     "      for (int e = 0; e < 4; ++e) qk_bf16_rn2(y[2 * e], y[2 * e + 1]);   // F6 = pr8 (PF4)\n"),
    ('        name=f"okc_attn_v298h3p{tag}_{arch}",\n',
     '        name=f"okc_attn_v298h3pf{tag}_{arch}",\n'),
]
# the three sum_copies finalize sites share one text (count 3)
PR8_LOOP_6 = "      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }\n"
PR8_LOOP_6_NEW = ("      for (int e = 0; e < 8; ++e) y[e] *= inv;\n"
                  "#pragma unroll\n"
                  "      for (int e = 0; e < 4; ++e) qk_bf16_rn2(y[2 * e], y[2 * e + 1]);   // F6 = pr8 (PF4)\n"
                  "#pragma unroll\n"
                  "      for (int e = 0; e < 8; ++e) ss += y[e] * y[e];\n")
PR8_LOOP_4 = "    for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }\n"
PR8_LOOP_4_NEW = ("    for (int e = 0; e < 8; ++e) y[e] *= inv;\n"
                  "#pragma unroll\n"
                  "    for (int e = 0; e < 4; ++e) qk_bf16_rn2(y[2 * e], y[2 * e + 1]);   // F6 = pr8 (PF4)\n"
                  "#pragma unroll\n"
                  "    for (int e = 0; e < 8; ++e) ss += y[e] * y[e];\n")


def main():
    src = open(BASE, encoding="utf-8").read()
    md5 = hashlib.md5(src.encode("utf-8")).hexdigest()
    if md5 != BASE_MD5:
        sys.exit(f"base md5 {md5} != {BASE_MD5}")
    for old, new in EDITS:
        n = src.count(old)
        if n != 1:
            sys.exit(f"anchor count {n} != 1: {old[:80]!r}")
        src = src.replace(old, new, 1)
    for old, new, want in ((PR8_LOOP_6, PR8_LOOP_6_NEW, 2), (PR8_LOOP_4, PR8_LOOP_4_NEW, 1)):
        n = src.count(old)
        if n != want:
            sys.exit(f"anchor count {n} != {want}: {old[:80]!r}")
        src = src.replace(old, new)
    if "pr8(" in src.split("__device__ __forceinline__ float pr8(float x) {", 1)[1].split("CPP_SRC", 1)[0]:
        sys.exit("a pr8 call site is left")
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists; refusing to overwrite")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(src)
    print("wrote", OUT, hashlib.md5(src.encode("utf-8")).hexdigest())


if __name__ == "__main__":
    main()
