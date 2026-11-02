#!/usr/bin/env python3
"""Build cand_keell_p.py (and the optional no-fence twin) from cand_keell_orig.py by exact-match edits.

Every edit asserts that its anchor text occurs exactly the expected number of times, so a changed base file fails
loudly. Run:  python3 -I make_cand_keell_p.py <orig> <out_p> [<out_p_nofence>]
Written by team NotPellew (Sonnet 5.5 audit, 2026-11-02). Pure text transformation, no imports of the candidate.
"""
import sys

orig_path, out_p = sys.argv[1], sys.argv[2]
out_nf = sys.argv[3] if len(sys.argv) > 3 else None
s = open(orig_path, encoding="utf-8").read()
LOG = []


def sub(tag, old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, f"{tag}: anchor found {n}x, expected {count}x"
    s = s.replace(old, new)
    LOG.append(tag)


# ---------------------------------------------------------------------------------------------------------- header
HEADER = '''# okc: problem=muse_prefill_layer
# =====================================================================================================================
# PORTABILITY-FIXED COPY of team keell0renz's published prefill layer. Prepared by team NotPellew, 2026-11-02.
#   Source:   https://github.com/keell0renz/muse-open-kernel-challenge, commit 34352903efb5f394b6fb2fb0ba7848afc39162f0,
#             kernels/muse_prefill_layer.py (verbatim copy kept beside this file as cand_keell_orig.py).
#   License:  Apache License 2.0 (the repository's LICENSE). The repository's NOTICE says: "Copyright 2026 team
#             keell0renz (Bohdan Agarkov). This product includes code from the following projects. Each kernel file keeps
#             the original attribution lines." Upstream attributions relevant to this file, kept in the original header
#             below and repeated here: vjeux/okc-2026 (commit f35a41e, Apache-2.0, the starting point of every board);
#             alygg77/okc-muse-spark-kernels (commit 6cae49a, Apache-2.0, "decode layer, MoE, prefill bases; pinned
#             cuBLASLt plans"); ZhimaoL/sglang (okc/cand12pre and okc/x-n72-naw okc_patch kernels, Apache-2.0: the prefill
#             FMHA fmha7 / N72).
#   MODIFIED by team NotPellew. Changes (all marked "NP-PORT" in the code), and nothing else:
#     NP-PORT-1  rel_sync(): full fence.proxy.async.shared::cta before every weight-ring slot release (the original body
#                is empty). Build switch KL_RELSYNC_FENCE (1 here).
#     NP-PORT-2  Effective norm weights (1 + w) are BF16 (g1p4, Triton loads, combine pw), as SGLang precomputes them.
#     NP-PORT-3  Post-norm branch (rms(branch)) is rounded to BF16 before the residual add, and the post-FFN scaled input
#                (f * (1 + w)) is rounded to BF16 before its RMS, in the CUDA boundary kernel (modes 0, 1, 2) and the Triton twin.
#     NP-PORT-4  GEMM1 gate and up are rounded to BF16 before SiLU(gate) * up (both epilogues).
#     NP-PORT-5  Q/K prep: normalized Q/K are BF16 before RoPE, RoPE output is BF16 before FP8, and scaled K / V
#                (x / scale) are BF16 before FP8 (CUDA kernel and Triton twin).
#     NP-PORT-6  Own-attention epilogues (non-default fallback kernels): the completed O / l * v_scale is BF16 before the
#                output RMS (the default fmha7 path already did this).
#     NP-PORT-7  T <= 8 tokens: FP32 router (FP32 normalized input x original FP32 router weight) and the sliced
#                unpooler (rows 0..1023 only, zero padded), as SGLang does and as TASK.md describes.
#   Not changed: kernel launch structure, tile tables, tuning pins, the single MoE weight layout, the attention kernels.
#   Nothing here was run on a GPU by the preparer; see AUDIT_sonnet.md for status.
# =====================================================================================================================
'''
first = s.split("\n", 1)
assert first[0] == "# okc: problem=muse_prefill_layer"
s = HEADER + first[1]
LOG.append("header")

# ------------------------------------------------------------------------------------------------ Python constants
sub("py-consts",
    "# --- Boundary ---\nBND_RECOMPUTE = True",
    "# NP-PORT-7: tiny-call contracts SGLang keeps (TASK.md 'Activations', baseline.py ROUTER_FP32_MAX_TOKENS / SLICED_UNPOOL_MAX_TOKENS)\n"
    "ROUTER_FP32_MAX_TOKENS = 8  # T <= this: FP32 router input x FP32 router weight (no BF16 hi/lo pair)\n"
    "SLICED_UNPOOL_MAX_TOKENS = 8  # T <= this: unpooler computes only this GPU's rows 0..UNPOOL_SLICE-1; the rest stays zero\n"
    "UNPOOL_SLICE = 1024\n"
    "KL_RELSYNC_FENCE = 1  # NP-PORT-1: 1 = full proxy fence in rel_sync (the original body is empty); 0 = original behaviour\n\n"
    "# --- Boundary ---\nBND_RECOMPUTE = True")

# --------------------------------------------------------------------------------------------- Triton qk_prep twin
sub("tr-qk-q",
    "    qe = qe * rq\n    qo = qo * rq\n",
    "    qe = (qe * rq).to(tl.bfloat16).to(tl.float32)  # NP-PORT-5: normalized Q is BF16 before RoPE\n"
    "    qo = (qo * rq).to(tl.bfloat16).to(tl.float32)\n")
sub("tr-qk-k",
    "    ke = ke * rk\n    ko = ko * rk\n    if ROPE:",
    "    ke = (ke * rk).to(tl.bfloat16).to(tl.float32)  # NP-PORT-5\n"
    "    ko = (ko * rk).to(tl.bfloat16).to(tl.float32)\n    if ROPE:")
sub("tr-qk-rope",
    "        ke, ko = ke * c - ko * s, ke * s + ko * c\n    qrow = q8_ptr",
    "        ke, ko = ke * c - ko * s, ke * s + ko * c\n"
    "    qe = qe.to(tl.bfloat16).to(tl.float32)  # NP-PORT-5: completed Q/K are BF16 before FP8\n"
    "    qo = qo.to(tl.bfloat16).to(tl.float32)\n"
    "    ke = ke.to(tl.bfloat16).to(tl.float32)\n"
    "    ko = ko.to(tl.bfloat16).to(tl.float32)\n    qrow = q8_ptr")
sub("tr-qk-scale",
    "        ke = ke / ks\n        ko = ko / ks\n        v = v / vs\n",
    "        ke = (ke / ks).to(tl.bfloat16).to(tl.float32)  # NP-PORT-5: scaled K / V are BF16 before FP8\n"
    "        ko = (ko / ks).to(tl.bfloat16).to(tl.float32)\n"
    "        v = (v / vs).to(tl.bfloat16).to(tl.float32)\n")

# ----------------------------------------------------------------------------------- Triton boundary / combine twin
sub("tr-bnd-gpost",
    "        b = b * (1.0 + tl.load(gpost_ptr + offs).to(tl.float32))\n"
    "    r1 = tl.rsqrt(tl.sum(b * b, 0) / H + 1e-8)",
    "        b = (b * (1.0 + tl.load(gpost_ptr + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)  # NP-PORT-2/3\n"
    "    r1 = tl.rsqrt(tl.sum(b * b, 0) / H + 1e-8)")
sub("tr-bnd-s",
    "tl.load(beta_ptr + offs) * (b * r1)\n",
    "tl.load(beta_ptr + offs) * (b * r1).to(tl.bfloat16).to(tl.float32)  # NP-PORT-3\n")
sub("tr-bnd-nout",
    "(s * r2 * (1.0 + tl.load(gpre_ptr + offs).to(tl.float32))).to(tl.bfloat16))",
    "(s * r2 * (1.0 + tl.load(gpre_ptr + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16))  # NP-PORT-2")
sub("tr-comb-early",
    "        pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)\n    if PDL:",
    "        pw = (1.0 + tl.load(pw_ptr + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)  # NP-PORT-2\n    if PDL:")
sub("tr-comb-late",
    "        pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)  # BF16 weight, applied as 1 + w",
    "        pw = (1.0 + tl.load(pw_ptr + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)  # BF16 effective weight (1 + w), NP-PORT-2")

# ------------------------------------------------------------------------------------------------------ prepare()
sub("prep-router",
    '    st["router_hilo"] = _split_router(weights["router"].float())\n',
    '    st["router_hilo"] = _split_router(weights["router"].float())\n'
    '    st["router_fp32"] = weights["router"].float().contiguous()  # NP-PORT-7: the weight\'s own precision, for T <= 8\n'
    '    st["unpooler_slice"] = st["unpooler"][:UNPOOL_SLICE]  # NP-PORT-7: view of the same storage, no second copy\n'
    '    # NP-PORT-7: effective (1 + w) of the pre-FFN norm as SGLang stores it (BF16), for the tiny FP32 router input\n'
    '    st["g1p_pre_ffn"] = (1.0 + weights["pre_ffn_norm"].float()).to(torch.bfloat16).float().contiguous()\n')
sub("build-fence",
    '    src = ("" if fast_scales else "#define MOE_FAST_SCALE 0\\n") + _CUDA_SRC + GLUE\n',
    '    src = ("" if fast_scales else "#define MOE_FAST_SCALE 0\\n") + f"#define KL_RELSYNC_FENCE {int(bool(KL_RELSYNC_FENCE))}\\n" + _CUDA_SRC + GLUE\n')

# ------------------------------------------------------------------------------------------------------ _mm tiny
sub("mm-tiny",
    '    T = x.shape[0]\n    choice = st["lt_choice"].get((T, name)) if st.get("lt_choice") else None\n',
    '    T = x.shape[0]\n'
    '    if name == "unpooler" and T <= SLICED_UNPOOL_MAX_TOKENS:  # NP-PORT-7: this GPU\'s 1/8 slice; the all-gather is the identity here\n'
    '        part = torch.mm(x, st["unpooler_slice"].t())  # [T, 1024] bf16\n'
    '        out = torch.zeros((T, HIDDEN), dtype=torch.bfloat16, device=x.device)\n'
    '        out[:, :UNPOOL_SLICE] = part\n'
    '        return out\n'
    '    choice = st["lt_choice"].get((T, name)) if st.get("lt_choice") else None\n')

# ---------------------------------------------------------------------------------------------- kernel_fn: tiny router
sub("kfn-tiny",
    "    # --- router + top-8 on a side stream, concurrent with the pooler GEMM ---\n    main = torch.cuda.current_stream()\n",
    "    # NP-PORT-7: up to ROUTER_FP32_MAX_TOKENS tokens SGLang routes from the FP32 normalized value (before its BF16 rounding)\n"
    "    # with the original FP32 router weight. T is a config value, so this branch is shape-only (no input-value branching).\n"
    "    router_in32 = None\n"
    "    if T <= ROUTER_FP32_MAX_TOKENS:\n"
    "        s1 = stream1  # T < BND_RC_MIN_T here, so the first boundary stored the FP32 stream\n"
    "        rr = torch.rsqrt(s1.pow(2).mean(-1, keepdim=True) + 1e-5)\n"
    "        router_in32 = s1 * rr * st[\"g1p_pre_ffn\"]\n"
    "    # --- router + top-8 on a side stream, concurrent with the pooler GEMM ---\n    main = torch.cuda.current_stream()\n")
sub("kfn-route-serial",
    '        logits = _mm(st, h, "router")\n    side.wait_stream(main)',
    '        logits = _mm(st, h, "router")\n    side.wait_stream(main)')  # unchanged anchor check
sub("kfn-route-side",
    '            logits = _mm(st, h, "router", side=True)  # [T, 512] fp32: hi | lo partial logits\n',
    '            if router_in32 is not None:  # NP-PORT-7: FP32 logits [T, 256]; the route kernel adds hi + lo, so lo = 0\n'
    '                lg32 = torch.mm(router_in32, st["router_fp32"].t())\n'
    '                logits = torch.cat([lg32, torch.zeros_like(lg32)], dim=1)\n'
    '            else:\n'
    '                logits = _mm(st, h, "router", side=True)  # [T, 512] fp32: hi | lo partial logits\n')

# --------------------------------------------------------------------------------------------------------- CUDA
sub("cu-helper",
    "#define DEVI __device__ __forceinline__\n\n// ---- programmatic dependent launch",
    "#define DEVI __device__ __forceinline__\n\n"
    "// NP-PORT: a completed GEMM / norm / attention value is BF16 where SGLang keeps a BF16 tensor; rounding the FP32 value\n"
    "// and promoting it back hands the consumer the same number with no materialized tensor.\n"
    "DEVI float bf16_rne(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }\n\n"
    "// ---- programmatic dependent launch")
sub("cu-g1p4",
    "// Norm weights stay BF16 exactly as given; kernels form 1 + w in fp32 when they load them (the same value an fp32\n"
    "// (1 + w) table would hold). g1p4: 4 consecutive weights (8-byte aligned) -> 1 + w.\n",
    "// Raw norm weights remain BF16 exactly as given. SGLang's effective (1 + w) weight is stored in BF16 (NP-PORT-2):\n"
    "// reproduce that boundary in registers. g1p4: four raw BF16 weights -> promoted BF16 effective values.\n")
sub("cu-g1p4-body",
    "  return make_float4(1.f + a.x, 1.f + a.y, 1.f + b.x, 1.f + b.y);\n}\nDEVI void mbar_wait",
    "  return make_float4(bf16_rne(1.f + a.x), bf16_rne(1.f + a.y), bf16_rne(1.f + b.x), bf16_rne(1.f + b.y));\n}\nDEVI void mbar_wait")
sub("cu-relsync",
    "DEVI void rel_sync() {\n}\n",
    "#ifndef KL_RELSYNC_FENCE\n#define KL_RELSYNC_FENCE 1\n#endif\n"
    "DEVI void rel_sync() {\n"
    "  // NP-PORT-1: the original body is empty. The consumers read the weight slot with generic loads and release it with an\n"
    "  // mbarrier arrive; the producer then overwrites it through the async proxy. Loads still in flight at the arrive can\n"
    "  // observe the refill unless a proxy fence orders them (MEASURED on H200, dev/research/FENCE_STRESS_2026-10-28.md).\n"
    "#if KL_RELSYNC_FENCE && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n"
    "  asm volatile(\"fence.proxy.async.shared::cta;\" ::: \"memory\");\n"
    "#endif\n"
    "}\n")
# GEMM1 epilogues (NP-PORT-4)
sub("cu-g1-a",
    "        const float gt = acc[4 * jj + b] * cs, up = acc[4 * jj + 2 + b] * cs;\n        const float h = silu_fast(gt) * up;\n",
    "        const float gt = bf16_rne(acc[4 * jj + b] * cs), up = bf16_rne(acc[4 * jj + 2 + b] * cs);  // NP-PORT-4\n        const float h = silu_fast(gt) * up;\n")
sub("cu-g1-b",
    "        const float h0 = silu_fast(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);\n"
    "        const float h1 = silu_fast(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);\n",
    "        const float h0 = silu_fast(bf16_rne(acc[4 * jj] * cs)) * bf16_rne(acc[4 * jj + 2] * cs);  // NP-PORT-4\n"
    "        const float h1 = silu_fast(bf16_rne(acc[4 * jj + 1] * cs)) * bf16_rne(acc[4 * jj + 3] * cs);\n")
# boundary kernel (NP-PORT-3)
sub("cu-bnd-mode2",
    "        s[c * 8 + 2 * i] = __fmaf_rn(av[2 * i], s[c * 8 + 2 * i], bv[2 * i] * (f.x * r1p));\n"
    "        s[c * 8 + 2 * i + 1] = __fmaf_rn(av[2 * i + 1], s[c * 8 + 2 * i + 1], bv[2 * i + 1] * (f.y * r1p));\n",
    "        s[c * 8 + 2 * i] = __fmaf_rn(av[2 * i], s[c * 8 + 2 * i], bv[2 * i] * bf16_rne(f.x * r1p));  // NP-PORT-3\n"
    "        s[c * 8 + 2 * i + 1] = __fmaf_rn(av[2 * i + 1], s[c * 8 + 2 * i + 1], bv[2 * i + 1] * bf16_rne(f.y * r1p));\n")
sub("cu-bnd-gpost",
    "      b[c * 8 + 0] *= g0.x; b[c * 8 + 1] *= g0.y; b[c * 8 + 2] *= g0.z; b[c * 8 + 3] *= g0.w;\n"
    "      b[c * 8 + 4] *= g1.x; b[c * 8 + 5] *= g1.y; b[c * 8 + 6] *= g1.z; b[c * 8 + 7] *= g1.w;\n",
    "      b[c * 8 + 0] = bf16_rne(b[c * 8 + 0] * g0.x); b[c * 8 + 1] = bf16_rne(b[c * 8 + 1] * g0.y); b[c * 8 + 2] = bf16_rne(b[c * 8 + 2] * g0.z); b[c * 8 + 3] = bf16_rne(b[c * 8 + 3] * g0.w);  // NP-PORT-3\n"
    "      b[c * 8 + 4] = bf16_rne(b[c * 8 + 4] * g1.x); b[c * 8 + 5] = bf16_rne(b[c * 8 + 5] * g1.y); b[c * 8 + 6] = bf16_rne(b[c * 8 + 6] * g1.z); b[c * 8 + 7] = bf16_rne(b[c * 8 + 7] * g1.w);\n")
sub("cu-bnd-s",
    "      if constexpr (MODE == 0) s[c * 8 + i] = av[i] * s[c * 8 + i] + bv[i] * (b[c * 8 + i] * r1);\n"
    "      else s[c * 8 + i] = __fmaf_rn(av[i], s[c * 8 + i], bv[i] * (b[c * 8 + i] * r1));  // MODE 2 rebuilds it identically\n",
    "      if constexpr (MODE == 0) s[c * 8 + i] = av[i] * s[c * 8 + i] + bv[i] * bf16_rne(b[c * 8 + i] * r1);  // NP-PORT-3\n"
    "      else s[c * 8 + i] = __fmaf_rn(av[i], s[c * 8 + i], bv[i] * bf16_rne(b[c * 8 + i] * r1));  // MODE 2 rebuilds it identically\n")
# qk_prep CUDA (NP-PORT-5)
sub("cu-qk-norm",
    "  const float r = rsqrtf(ss / 64.f + 1e-5f);\n#pragma unroll\n  for (int i = 0; i < 8; ++i) x[i] *= r;\n"
    "  if constexpr (ROPE) {\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n"
    "      const float c = cs[d0 / 2 + j], s = sn[d0 / 2 + j];\n      const float e = x[2 * j], o = x[2 * j + 1];\n"
    "      x[2 * j] = e * c - o * s;\n      x[2 * j + 1] = e * s + o * c;\n    }\n  }\n}\n",
    "  const float r = rsqrtf(ss / 64.f + 1e-5f);\n#pragma unroll\n  for (int i = 0; i < 8; ++i) x[i] = bf16_rne(x[i] * r);  // NP-PORT-5: normalized Q/K are BF16 before RoPE\n"
    "  if constexpr (ROPE) {\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n"
    "      const float c = cs[d0 / 2 + j], s = sn[d0 / 2 + j];\n      const float e = x[2 * j], o = x[2 * j + 1];\n"
    "      x[2 * j] = e * c - o * s;\n      x[2 * j + 1] = e * s + o * c;\n    }\n"
    "#pragma unroll\n    for (int i = 0; i < 8; ++i) x[i] = bf16_rne(x[i]);  // NP-PORT-5: completed Q/K are BF16 before FP8\n  }\n}\n")
sub("cu-qk-k",
    "      for (int i = 0; i < 8; ++i) x[i] = __fdiv_rn(x[i], ks);\n",
    "      for (int i = 0; i < 8; ++i) x[i] = bf16_rne(__fdiv_rn(x[i], ks));  // NP-PORT-5: scaled K is BF16 before FP8\n")
sub("cu-qk-v",
    "      for (int i = 0; i < 8; ++i) x[i] = __fdiv_rn(x[i], vs);\n",
    "      for (int i = 0; i < 8; ++i) x[i] = bf16_rne(__fdiv_rn(x[i], vs));  // NP-PORT-5: scaled V is BF16 before FP8\n")
# own attention epilogues (NP-PORT-6)
sub("cu-attn-own",
    "    o[4 * jj] *= iA; o[4 * jj + 1] *= iA; o[4 * jj + 2] *= iB; o[4 * jj + 3] *= iB;\n",
    "    o[4 * jj] = bf16_rne(o[4 * jj] * iA); o[4 * jj + 1] = bf16_rne(o[4 * jj + 1] * iA);  // NP-PORT-6\n"
    "    o[4 * jj + 2] = bf16_rne(o[4 * jj + 2] * iB); o[4 * jj + 3] = bf16_rne(o[4 * jj + 3] * iB);\n")
sub("cu-attn-merge",
    "    o0[r] *= inv; o1[r] *= inv;\n",
    "    o0[r] = bf16_rne(o0[r] * inv); o1[r] = bf16_rne(o1[r] * inv);  // NP-PORT-6\n", count=2)

open(out_p, "w", encoding="utf-8").write(s)
print("edits:", len(LOG), LOG)
if out_nf:
    t = s
    assert t.count("KL_RELSYNC_FENCE = 1  #") == 1
    t = t.replace("KL_RELSYNC_FENCE = 1  #", "KL_RELSYNC_FENCE = 0  #")
    t = t.replace("#     NP-PORT-1  rel_sync(): full fence.proxy.async.shared::cta before every weight-ring slot release (the original body\n"
                  "#                is empty). Build switch KL_RELSYNC_FENCE (1 here).",
                  "#     NP-PORT-1  (NOFENCE TWIN) rel_sync() keeps the original empty body: KL_RELSYNC_FENCE = 0 in this file.")
    open(out_nf, "w", encoding="utf-8").write(t)
    print("wrote nofence twin")
