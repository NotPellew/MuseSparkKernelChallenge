"""Generate cand_keell_p.py from the verbatim cand_keell_orig.py (team NotPellew, 2026-11-02).

Every edit is an exact string replacement that must match exactly once. The script refuses to run if the
orig md5 differs. Run from the repo root:  python3 -I problems/attention_decode/pubbase_20261102/keell/make_keell_p.py
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG = os.path.join(HERE, "cand_keell_orig.py")
OUT = os.path.join(HERE, "cand_keell_p.py")
ORIG_MD5 = "86058fd8f70886b96e9280e6f9129d21"
LICENSE = "/tmp/keell_opus_attn_oKp2/repo/LICENSE"   # their Apache-2.0 LICENSE (commit 34352903), embedded at the end

HEADER = '''# okc: problem=muse_attention_decode
# ---- NotPellew attribution and change list (2026-11-02) ----
# Source: https://github.com/keell0renz/muse-open-kernel-challenge commit 34352903efb5f394b6fb2fb0ba7848afc39162f0,
#   file kernels/muse_attention_decode.py (md5 86058fd8f70886b96e9280e6f9129d21; unchanged at 8e30e1be). Apache License 2.0
#   (full text at the end of this file). Copyright 2026 team keell0renz (Bohdan Agarkov).
# Their NOTICE (Apache License 2.0 attributions, kept as required):
#   - vjeux/okc-2026 (https://github.com/vjeux/okc-2026, commit f35a41e): the starting point of every board.
#     "Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0."
#   - alygg77/okc-muse-spark-kernels (commit 6cae49a): "Submitted by alygg77 under the Apache License 2.0 with this notice retained."
#   - chenwainuo/okc (muse_bf16_proj/submission.py @ 3d418e1).
#   - ZhimaoL/sglang (okc/x-vfgpdl, okc/cand12pre, okc/x-n72-naw okc_patch kernels): verify-attention kernels (wst, vfg).
#   - Madhavan113/ParadigmKernelChallenge (c0f3460, dab77b3, 012d92b): TMA bulk-reduction merge in attention decode.
#   - Matsvei (kernarc user 'matvey'; OKC submissions are licensed under the Apache License 2.0).
#   (Their NOTICE also lists NathenFernandes/muse-bf16-proj under MIT, for kernels/muse_bf16_proj.py only; none of it is here.)
# Modified by team NotPellew. Changes (generator make_keell_p.py; audit AUDIT_opus.md):
#   F1 ZhimaoL verify routes OFF (ZH_ENABLE = False): wst / vp2 are neither built nor routed, so every shape runs the
#      vjeux kernels. Reason: wst and vp2 accumulate Q.K^T in f16 (SGLang's FA3 uses fp32) and skip every SGLang BF16
#      boundary (Q/K after the norm, after RoPE, K/V after the scale, O before the norm-gate).
#   F2 "-DZH_SCH=1" removed from both ZhimaoL build flag lists (that flag selects his piecewise-linear Schraudolph exp,
#      marked "measurement builds only" by keell0renz). Dead code while F1 holds; kept so a later re-enable is exact-exp.
#   F3 vjeux CUDA, Q (both q passes) and new K: the RMS-normalized value is rounded to BF16 before RoPE (SGLang
#      FusedQKNorm). Same edit as our accepted bf16_boundary_v2 repair of hard3.
#   F4 vjeux CUDA, Q (both q passes) and new K: the completed (rotated or not) value is rounded to BF16 before the FP8 /
#      f16 cast (SGLang's FusedQKNorm writes BF16 q / k). Same edit as bf16_boundary_v2.
#   F5 vjeux CUDA, new K / V writer: the scaled value is rounded to BF16 before the E4M3 cast (SGLang divides the BF16
#      k / v by the scale in BF16, then casts). Same edit as bf16_boundary_v2.
#   F6 vjeux CUDA, pr8(): the normalized attention output is rounded to BF16 before rmsnorm * sigmoid(gate) (SGLang's FA3
#      writes BF16 O; rms_norm_gate reads it). pr8 was vjeux's identity probe hook at exactly that site in every finalize.
#   F7 _fallback (PyTorch path, unscored shapes): BF16 after the norm and after RoPE for q and k, BF16 after the K / V
#      scale, qk_scale_factor moved from q to the softmax scale (as SGLang). Same edit as bf16_boundary_v2.
#   F8 load_inline name okc_attn_v298bulk -> okc_attn_v298bulk_np1, so a cached build of the original is not reused.
#   F9 This header, a note replacing their stray "MEASUREMENT BUILD ONLY" comment, and the Apache-2.0 text at the end.
# Nothing else is changed: no tuning, no plan, split, launch or kernel-structure edit.
# ---- end NotPellew header ----
'''

EDITS = [
    # F6 + helper for F3-F5
    ("// conformance sensitivity probe only : round the attention output, which SGLang keeps in\n"
     "// BF16 before rmsnorm * gate, to e4m3 -- the precision check must reject that build\n"
     "__device__ __forceinline__ float pr8(float x) {\n"
     "  return x;\n"
     "}\n",
     "// NotPellew F6: the normalized attention output, which SGLang keeps in BF16 before rmsnorm * gate (FA3 writes a\n"
     "// BF16 O; rms_norm_gate reads it), is rounded to BF16 here, at vjeux's probe hook used by every finalize\n"
     "__device__ __forceinline__ float pr8(float x) {\n"
     "  return __bfloat162float(__float2bfloat16_rn(x));\n"
     "}\n"
     "// NotPellew F3-F5: round-to-nearest-even FP32 -> BF16 -> FP32 (SGLang's BF16 q / k / scaled k, v boundaries)\n"
     "__device__ __forceinline__ float qk_bf16_rn(float x) {\n"
     "  return __bfloat162float(__float2bfloat16_rn(x));\n"
     "}\n"),
    # F3 Q, QDIRECT pass (16 dims per thread)
    ("      for (int e = 0; e < 16; ++e) x[e] *= r;\n      if (p.rope) {\n",
     "      for (int e = 0; e < 16; ++e) x[e] = qk_bf16_rn(x[e] * r);   // NotPellew F3\n      if (p.rope) {\n"),
    # F4 Q, QDIRECT pass
    ("      const int hk4 = hh >> 3, gg4 = hh & 7;\n",
     "      // NotPellew F4: completed (RoPE or not) q in BF16 before the e4m3 cast\n"
     "#pragma unroll\n"
     "      for (int e = 0; e < 16; ++e) x[e] = qk_bf16_rn(x[e]);\n"
     "      const int hk4 = hh >> 3, gg4 = hh & 7;\n"),
    # F3 Q, generic pass (8 dims per thread)
    ("    for (int e = 0; e < 8; ++e) x[e] *= r;\n    if (p.rope) {\n",
     "    for (int e = 0; e < 8; ++e) x[e] = qk_bf16_rn(x[e] * r);   // NotPellew F3\n    if (p.rope) {\n"),
    # F4 Q, generic pass
    ("    // f16 query pre-scaled to log2 units, staged in the (still free) last pipeline stage\n",
     "    // NotPellew F4: completed (RoPE or not) q in BF16 before the e4m3 / f16 cast and any scaling\n"
     "#pragma unroll\n"
     "    for (int e = 0; e < 8; ++e) x[e] = qk_bf16_rn(x[e]);\n"
     "    // f16 query pre-scaled to log2 units, staged in the (still free) last pipeline stage\n"),
    # F3 new K
    ("        for (int e = 0; e < 8; ++e) x[e] *= r;\n        if (p.rope && live) {\n",
     "        for (int e = 0; e < 8; ++e) x[e] = qk_bf16_rn(x[e] * r);   // NotPellew F3\n        if (p.rope && live) {\n"),
    # F4 new K
    ("        sc = __fdividef(1.f, kscale);   // (MUFU.RCP: no IEEE slow-path call and its branches on the once-path;\n",
     "        // NotPellew F4: completed (RoPE or not) k in BF16 before the scale and the e4m3 cast\n"
     "#pragma unroll\n"
     "        for (int e = 0; e < 8; ++e) x[e] = qk_bf16_rn(x[e]);\n"
     "        sc = __fdividef(1.f, kscale);   // (MUFU.RCP: no IEEE slow-path call and its branches on the once-path;\n"),
    # F5 K / V writer
    ("          w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);\n"
     "          w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);\n",
     "          w0 |= (uint32_t)to_e4m3(qk_bf16_rn(x[e] * sc)) << (8 * e);       // NotPellew F5\n"
     "          w1 |= (uint32_t)to_e4m3(qk_bf16_rn(x[4 + e] * sc)) << (8 * e);   // NotPellew F5\n"),
    # F8
    ('        name=f"okc_attn_v298bulk{tag}_90a",\n',
     '        name=f"okc_attn_v298bulk_np1{tag}_90a",   # NotPellew F8\n'),
    # F7 fallback
    ('    q = _rms(q_in.reshape(batch, length, hq, d)) * cfg["qk_scale_factor"]\n'
     '    k = _rms(k_in.reshape(batch, length, hkv, d))\n',
     '    # NotPellew F7: BF16 after the norm (and after RoPE below), qk_scale_factor in the softmax scale, as SGLang\n'
     '    q = _rms(q_in.reshape(batch, length, hq, d)).to(torch.bfloat16).float()\n'
     '    k = _rms(k_in.reshape(batch, length, hkv, d)).to(torch.bfloat16).float()\n'),
    ('    q = q.to(torch.bfloat16)\n    table = data["page_table"].long()\n',
     '    q = q.to(torch.bfloat16)\n    k = k.to(torch.bfloat16).float()   # NotPellew F7\n    table = data["page_table"].long()\n'),
    ('    k_cache[slots] = (k / k_scale).to(torch.float8_e4m3fn)\n'
     '    v_cache[slots] = (v_in.reshape(batch, length, hkv, d).float() / v_scale).to(torch.float8_e4m3fn)\n',
     '    k_cache[slots] = (k / k_scale).to(torch.bfloat16).to(torch.float8_e4m3fn)   # NotPellew F7\n'
     '    v_cache[slots] = (v_in.reshape(batch, length, hkv, d).float() / v_scale).to(torch.bfloat16).to(torch.float8_e4m3fn)\n'),
    ('keys) * cfg["sm_scale"]\n',
     'keys) * (cfg["sm_scale"] * cfg["qk_scale_factor"])   # NotPellew F7\n'),
    # F9 stray comment
    ("# MEASUREMENT BUILD ONLY (his piecewise-linear exp): never submit this file.\n",
     "# NotPellew F9: keell0renz left the line \"MEASUREMENT BUILD ONLY (his piecewise-linear exp): never submit this file.\"\n"
     "# here. Their build flags below selected that exp (-DZH_SCH=1); F2 removes the flag and F1 turns these routes off.\n"),
    # F1
    ("ZH_VFG_SLIDING = False\n",
     "ZH_VFG_SLIDING = False\n"
     "ZH_ENABLE = False   # NotPellew F1: ZhimaoL wst / vp2 routes off (f16 Q.K^T accumulation, no SGLang BF16 boundaries)\n"),
    ("    jobs = [_module]\n    jobs.append(_zh_build_wst)\n    jobs.append(_zh_build_vfg)\n",
     "    jobs = [_module]\n    if ZH_ENABLE:   # NotPellew F1\n        jobs.append(_zh_build_wst)\n        jobs.append(_zh_build_vfg)\n"),
    ("    \"\"\"'wst' / 'vfg' / 'vp2' for the scored verify shapes his kernels cover, else None (decided by config and shapes only).\"\"\"\n",
     "    \"\"\"'wst' / 'vfg' / 'vp2' for the scored verify shapes his kernels cover, else None (decided by config and shapes only).\"\"\"\n"
     "    if not ZH_ENABLE:   # NotPellew F1\n        return None\n"),
    # F2
    ('"-DOKC_WST_ACC32=1", "-DZH_SCH=1"]', '"-DOKC_WST_ACC32=1"]   # NotPellew F2: no -DZH_SCH=1'),
    ('"-U__CUDA_NO_HALF2_OPERATORS__", "-DZH_SCH=1"]', '"-U__CUDA_NO_HALF2_OPERATORS__"]   # NotPellew F2: no -DZH_SCH=1'),
]


def main():
    src = open(ORIG, encoding="utf-8").read()
    md5 = hashlib.md5(src.encode("utf-8")).hexdigest()
    if md5 != ORIG_MD5:
        sys.exit(f"orig md5 {md5} != {ORIG_MD5}")
    first, rest = src.split("\n", 1)
    if first != "# okc: problem=muse_attention_decode":
        sys.exit("unexpected first line")
    for old, new in EDITS:
        n = rest.count(old)
        if n != 1:
            sys.exit(f"anchor count {n} != 1: {old[:80]!r}")
        rest = rest.replace(old, new, 1)
    lic = open(LICENSE, encoding="utf-8").read()
    lic_lines = ["# " + ln if ln.strip() else "#" for ln in lic.rstrip("\n").split("\n")]
    out = HEADER + rest.rstrip("\n") + "\n\n\n# ---- Apache License 2.0 (LICENSE of keell0renz/muse-open-kernel-challenge @ 34352903) ----\n" \
        + "\n".join(lic_lines) + "\n"
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists; refusing to overwrite")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(out)
    print("wrote", OUT, hashlib.md5(out.encode("utf-8")).hexdigest(), len(EDITS), "edits")


if __name__ == "__main__":
    main()
