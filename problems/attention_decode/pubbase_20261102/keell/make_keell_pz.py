"""Generate the OPTIONAL cand_keell_pz.py from cand_keell_p.py (team NotPellew, 2026-11-02).

pz = p with the ZhimaoL verify routes switched back ON (F1 reversed), their measurement-only exp still removed (F2),
and every SGLang BF16 boundary added inside the two routed ZhimaoL kernels (wst_ct14b, vp2_kernel). Their Q.K^T
wgmma still accumulates in f16 (SGLang's FA3: fp32). That is a precision question for Yannic: DO NOT okc-check pz
before he rules on it (AGENTS.md: a RULE-BREAK variant is never okc-checked). See AUDIT_opus.md, decision D-ZH.
Run from the repo root:  python3 -I problems/attention_decode/pubbase_20261102/keell/make_keell_pz.py
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "cand_keell_p.py")
OUT = os.path.join(HERE, "cand_keell_pz.py")
SRC_MD5 = "2426fa207b5ce607d4e329a619ec3871"

PZ_NOTE = (
    "# okc: problem=muse_attention_decode\n"
    "# ---- NotPellew pz (OPTIONAL variant, 2026-11-02): HOLD until Yannic rules on f16 Q.K^T accumulation ----\n"
    "# pz = cand_keell_p.py (md5 2426fa207b5ce607d4e329a619ec3871) with these changes only (generator make_keell_pz.py):\n"
    "#   Z1 ZH_ENABLE = True: F1 reversed, the ZhimaoL wst (full verify, batch 16-24) and vp2 (sliding verify, batch 1)\n"
    "#      routes are built and used again. F2 stays: both build with his exact exp (no -DZH_SCH=1).\n"
    "#   Z2 wst Q: BF16 after the norm, before the e4m3 cast (no RoPE on full layers).\n"
    "#   Z3 wst new K / V: K in BF16 after the norm, then BF16 after the 1/k_scale product; V in BF16 after 1/v_scale.\n"
    "#   Z4 wst O: the normalized attention output in BF16 before rmsnorm * sigmoid(gate).\n"
    "#   Z5 vp2 Q (tensor-core rows): BF16 after the norm and after RoPE, before the e4m3 cast.\n"
    "#   Z6 vp2 new K / V: K BF16 after the norm, after RoPE and after the scale; V BF16 after the scale.\n"
    "#   Z7 vp2 new-row q (SIMT part): BF16 after the norm and after RoPE, before the e4m3 cast.\n"
    "#   Z8 vp2 O: the normalized attention output in BF16 before rmsnorm * sigmoid(gate).\n"
    "# NOT changed: both kernels accumulate Q.K^T in f16 (wgmma .f16.e4m3.e4m3) and form exp arguments in f16; wst builds\n"
    "# with --use_fast_math (as FA3 does). The vfg_kernel / vfgm_kernel routes stay off (ZH_VFG_SLIDING, ZH_VFG_FULL1 False)\n"
    "# and are not repaired.\n"
)

EDITS = [
    # Z1
    ("ZH_ENABLE = False   # NotPellew F1: ZhimaoL wst / vp2 routes off (f16 Q.K^T accumulation, no SGLang BF16 boundaries)\n",
     "ZH_ENABLE = True   # NotPellew pz Z1: F1 reversed (wst / vp2 on); see the pz header\n"),
    # helpers, one per TU
    ("#include <cuda_fp8.h>\n#ifndef ZH_SCH\n#define ZH_SCH 0\n#endif\n",
     "#include <cuda_fp8.h>\n#ifndef ZH_SCH\n#define ZH_SCH 0\n#endif\n"
     "// NotPellew pz: round-to-nearest-even FP32 -> BF16 -> FP32 (SGLang's BF16 activation boundaries)\n"
     "__device__ __forceinline__ float zh_bf16_rn(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }\n"),
    ("__device__ __forceinline__ __half2 v_h2(uint32_t v) { return *reinterpret_cast<__half2*>(&v); }\n",
     "// NotPellew pz: round-to-nearest-even FP32 -> BF16 -> FP32 (SGLang's BF16 activation boundaries)\n"
     "__device__ __forceinline__ float zh_bf16_rn(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }\n"
     "__device__ __forceinline__ __half2 v_h2(uint32_t v) { return *reinterpret_cast<__half2*>(&v); }\n"),
    # Z2 wst Q
    ("make_float2(x[rr][4 * c4] * rn, x[rr][4 * c4 + 1] * rn)",
     "make_float2(zh_bf16_rn(x[rr][4 * c4] * rn), zh_bf16_rn(x[rr][4 * c4 + 1] * rn))"),
    ("make_float2(x[rr][4 * c4 + 2] * rn, x[rr][4 * c4 + 3] * rn)",
     "make_float2(zh_bf16_rn(x[rr][4 * c4 + 2] * rn), zh_bf16_rn(x[rr][4 * c4 + 3] * rn))"),
    # Z3 wst new K / V
    ("            const float sc = nisv ? rcp_v : rsqrtf(ss * (1.0f / 64) + eps) * rcp_k;\n",
     "            // NotPellew pz Z3: K -> BF16 after the norm, then the scale; V (raw BF16) * 1 is exact\n"
     "            const float rn_ = nisv ? 1.f : rsqrtf(ss * (1.0f / 64) + eps);\n"
     "            const float sc = nisv ? rcp_v : rcp_k;\n"
     "#pragma unroll\n"
     "            for (int i = 0; i < 8; i++) x[i] = zh_bf16_rn(x[i] * rn_);\n"),
    ("make_float2(x[0] * sc, x[1] * sc)", "make_float2(zh_bf16_rn(x[0] * sc), zh_bf16_rn(x[1] * sc))"),
    ("make_float2(x[2] * sc, x[3] * sc)", "make_float2(zh_bf16_rn(x[2] * sc), zh_bf16_rn(x[3] * sc))"),
    ("make_float2(x[4] * sc, x[5] * sc)", "make_float2(zh_bf16_rn(x[4] * sc), zh_bf16_rn(x[5] * sc))"),
    ("make_float2(x[6] * sc, x[7] * sc)", "make_float2(zh_bf16_rn(x[6] * sc), zh_bf16_rn(x[7] * sc))"),
    # Z4 wst O
    ("    for (int i = 0; i < 8; i++) { a[i] *= inv; ss += a[i] * a[i]; }\n",
     "    for (int i = 0; i < 8; i++) { a[i] = zh_bf16_rn(a[i] * inv); ss += a[i] * a[i]; }   // NotPellew pz Z4\n"),
    # Z5 vp2 Q (10-space indentation: vp2_kernel; vfg_kernel's copy is indented 12 and stays unchanged)
    ("\n          float const ev = x[e][4 * c4 + 2 * i2] * rn, od = x[e][4 * c4 + 2 * i2 + 1] * rn;\n"
     "          x[e][4 * c4 + 2 * i2] = ev * cs - od * sn;\n"
     "          x[e][4 * c4 + 2 * i2 + 1] = ev * sn + od * cs;\n",
     "\n          float const ev = zh_bf16_rn(x[e][4 * c4 + 2 * i2] * rn), od = zh_bf16_rn(x[e][4 * c4 + 2 * i2 + 1] * rn);   // NotPellew pz Z5\n"
     "          x[e][4 * c4 + 2 * i2] = zh_bf16_rn(ev * cs - od * sn);\n"
     "          x[e][4 * c4 + 2 * i2 + 1] = zh_bf16_rn(ev * sn + od * cs);\n"),
    # Z6 vp2 new K / V
    ("      kv.x *= krn; kv.y *= krn;\n"
     "      uint32_t const k8 = v_e4m3x2((kv.x * ck - kv.y * sk) * k_rscale, (kv.x * sk + kv.y * ck) * k_rscale);\n"
     "      uint32_t const v8 = v_e4m3x2(vv.x * v_rscale, vv.y * v_rscale);\n",
     "      kv.x = zh_bf16_rn(kv.x * krn); kv.y = zh_bf16_rn(kv.y * krn);   // NotPellew pz Z6\n"
     "      float const kr0 = zh_bf16_rn(kv.x * ck - kv.y * sk), kr1 = zh_bf16_rn(kv.x * sk + kv.y * ck);\n"
     "      uint32_t const k8 = v_e4m3x2(zh_bf16_rn(kr0 * k_rscale), zh_bf16_rn(kr1 * k_rscale));\n"
     "      uint32_t const v8 = v_e4m3x2(zh_bf16_rn(vv.x * v_rscale), zh_bf16_rn(vv.y * v_rscale));\n"),
    # Z7 vp2 new-row q
    ("      qv.x *= qrn; qv.y *= qrn;\n"
     "      uint32_t const q8 = v_e4m3x2(qv.x * cq - qv.y * sq, qv.x * sq + qv.y * cq);\n",
     "      qv.x = zh_bf16_rn(qv.x * qrn); qv.y = zh_bf16_rn(qv.y * qrn);   // NotPellew pz Z7\n"
     "      uint32_t const q8 = v_e4m3x2(zh_bf16_rn(qv.x * cq - qv.y * sq), zh_bf16_rn(qv.x * sq + qv.y * cq));\n"),
    # Z8 vp2 O (6-space indentation: vp2_kernel; vfgm_kernel's copy is indented 4 and stays unchanged)
    ("\n      b0 *= inv; b1 *= inv;\n",
     "\n      b0 = zh_bf16_rn(b0 * inv); b1 = zh_bf16_rn(b1 * inv);   // NotPellew pz Z8\n"),
]


def main():
    src = open(SRC, encoding="utf-8").read()
    md5 = hashlib.md5(src.encode("utf-8")).hexdigest()
    if md5 != SRC_MD5:
        sys.exit(f"p md5 {md5} != {SRC_MD5}")
    first, rest = src.split("\n", 1)
    if first != "# okc: problem=muse_attention_decode":
        sys.exit("unexpected first line")
    for old, new in EDITS:
        n = rest.count(old)
        if n != 1:
            sys.exit(f"anchor count {n} != 1: {old[:90]!r}")
        rest = rest.replace(old, new, 1)
    out = PZ_NOTE + rest
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists; refusing to overwrite")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(out)
    print("wrote", OUT, hashlib.md5(out.encode("utf-8")).hexdigest(), len(EDITS), "edits")


if __name__ == "__main__":
    main()
