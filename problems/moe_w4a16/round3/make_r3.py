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
  r3_rel.py   r3_c1b.py with OKC_RELDIET=1 in TINY / TINY2 / MID (preflight only: fence / war counts of the release diet).

Round 3b (orchestrator, 2026-10-29 ~21:30Z: more ideas in the same box run), three more dormant macros, all 0 by default
(the default builds' device code stays c1b's; preflight checks it):
    OKC_RELDIET=1  Sonnet idea 2 "release diet" in the WS builds: the A credit becomes __syncwarp + red.release.gpu
                   (no __threadfence), the WS helper's tail fence before WS_JOIN goes, and the grid-barrier arrival
                   becomes one atom.release.gpu (no __threadfence). Output must stay correct (checked).
    OKC_ABL=mask   Sonnet idea 3 ablation ladder, TIMING ONLY (wrong output by design, never shippable): 1 = no A
                   epilogue inter stores, 2 = no B epilogue ybuf stores, 4 = no ss shuffles + atomic; in the WS helper and
                   in the WSBL tail. The removed values are XOR-folded into an opaque sink so the math stays.
    OKC_STPD=1     KernelLab D3 rider (with OKC_STP): a write-only stamp per B unit after its epilogue,
                   p.dbg[G * 32 + j * 256 + rb] (j < 64), and CTA 0 dumps the job -> pair table once after routing at
                   p.dbg[G * 32 + 64 * 256 + k]: [0] njS [1] njF [2] pairs [3 + j] jS [67 + j] jC [131 + i] ent (token * 8 + slot).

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
               + "): + dormant OKC_SKSM, round-3 stamp slots and OKC_RELDIET / OKC_ABL / OKC_STPD (3b). Measurement only, never a submission.\n")
    return first + "\n" + rest


def probe3b(t):
    """round 3b: OKC_RELDIET / OKC_ABL / OKC_STPD (all dormant by default)"""
    t = rep(t, "#ifndef OKC_STP\n",
            "#ifndef OKC_RELDIET\n#define OKC_RELDIET 0  // round 3b: release diet at the A credit and the grid-barrier arrival (Sonnet idea 2)\n#endif\n"
            "#ifndef OKC_ABL\n#define OKC_ABL 0  // round 3b: TIMING-ONLY ablation mask (1 inter stores, 2 ybuf stores, 4 ss shuffles + atomic)\n#endif\n"
            "#ifndef OKC_STPD\n#define OKC_STPD 0  // round 3b: D3 per-B-unit write-only stamps + job table dump (needs OKC_STP)\n#endif\n"
            "#if OKC_STPD && !OKC_STP\n#error \"OKC_STPD needs OKC_STP\"\n#endif\n"
            "#if OKC_RELDIET\n"
            "#define R3_CREDIT(ptr, v) asm volatile(\"red.release.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(ptr), \"r\"(v) : \"memory\")\n"
            "#define R3_FENCE() do {} while (0)\n"
            "#else\n#define R3_CREDIT(ptr, v) atomicAdd((ptr), (v))\n#define R3_FENCE() __threadfence()\n#endif\n"
            "#ifndef OKC_STP\n")
    # ---- WS skinny ring region (WSBL tail: E2 / E3 / D3)
    i = t.index("#if OKC_UR\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, unsigned char* ring);\n")
    j = t.index("__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring)")
    r = t[i:j]
    r = rep(r, "      if (tk < cnt) {\n        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n"
               "        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n      }\n"
               "      sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n      sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n"
               "      sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n    }\n",
            "#if OKC_ABL & 2\n      r3sink ^= __float_as_uint(v0f) ^ __float_as_uint(v1f);  // round 3b E2: no ybuf stores (timing only)\n#else\n"
            "      if (tk < cnt) {\n        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n"
            "        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n      }\n#endif\n"
            "#if OKC_ABL & 4\n      r3sink ^= __float_as_uint(sq);  // round 3b E3: no ss shuffles + atomic (timing only)\n#else\n"
            "      sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n      sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n"
            "      sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n#endif\n    }\n"
            "#if OKC_ABL\n    if (p.zero == 0x5eedu) p.ctr[7] = (int)r3sink;  // opaque: never true, keeps the removed values' math\n#endif\n"
            "#if OKC_STPD\n    if (lane == 0 && p.dbg && j < 64) p.dbg[gridDim.x * STP_W + j * 256 + rb] = gtimer();  // round 3b D3: B unit done (WSBL)\n#endif\n")
    r = rep(r, "    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int w = 0; w < NW; ++w) {\n"
               "      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);\n",
            "    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);\n#if OKC_ABL\n    uint32_t r3sink = 0u;\n#endif\n#pragma unroll\n    for (int w = 0; w < NW; ++w) {\n"
            "      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);\n")
    t = t[:i] + r + t[j:]
    # ---- ur_credit (TG A credit)
    t = rep(t, "    atomicAdd(p.doneA + jj, b - a);\n  }\n}\n#else\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {",
            "    R3_CREDIT(p.doneA + jj, b - a);  // round 3b: red.release under OKC_RELDIET\n  }\n}\n#else\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {")
    # ---- WS helper region: credit fences, non-TG credit, E1 / E2 / E3, D3, tail fence
    i = t.index("__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {")
    j = t.index("  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier\n}\n", i) + len("  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier\n}\n")
    h = t[i:j]
    h = rep(h, "        __threadfence();\n        __syncwarp();\n        if (lane == 0) {\n",
            "        R3_FENCE();  // round 3b: no fence under OKC_RELDIET (the credit is a release)\n        __syncwarp();\n        if (lane == 0) {\n", n=2)
    h = rep(h, "            atomicAdd(p.doneA + jj, b - a);\n", "            R3_CREDIT(p.doneA + jj, b - a);\n")
    h = rep(h, "  const int gg = lane >> 2, tt = lane & 3;\n", "  const int gg = lane >> 2, tt = lane & 3;\n#if OKC_ABL\n  uint32_t r3sink = 0u;\n#endif\n", n=2)
    h = rep(h, "          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n",
            "#if OKC_ABL & 1\n          r3sink ^= (uint32_t)__bfloat16_as_ushort(__float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));  // round 3b E1 (timing only)\n#else\n"
            "          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n#endif\n")
    h = rep(h, "        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n"
               "          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n"
               "        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n"
               "        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n      }\n    }\n",
            "#if OKC_ABL & 2\n        r3sink ^= __float_as_uint(v0f) ^ __float_as_uint(v1f);  // round 3b E2 (timing only)\n#else\n"
            "        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n"
            "          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n#endif\n"
            "#if OKC_ABL & 4\n        r3sink ^= __float_as_uint(sq);  // round 3b E3 (timing only)\n#else\n"
            "        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n"
            "        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n#endif\n      }\n"
            "#if OKC_STPD\n      if (lane == 0 && p.dbg && j < 64) p.dbg[gridDim.x * STP_W + j * 256 + rb] = gtimer();  // round 3b D3: B unit done\n#endif\n    }\n")
    h = rep(h, "  __threadfence();\n  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier\n}\n",
            "#if OKC_ABL\n  if (p.zero == 0x5eedu) p.ctr[7] = (int)r3sink;  // opaque: never true, keeps the removed values' math\n#endif\n"
            "  R3_FENCE();  // round 3b: under OKC_RELDIET the grid-barrier arrival (a release after WS_JOIN + CTA_SYNC) covers these stores\n"
            "  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier\n}\n")
    t = t[:i] + h + t[j:]
    # ---- grid barrier arrival
    t = rep(t, "    int* bc = p.ctr + 4 + (S.gen & 1);\n    __threadfence();\n    STP(16);\n    const int old = atomicAdd(bc, 1);\n",
            "    int* bc = p.ctr + 4 + (S.gen & 1);\n#if OKC_RELDIET\n    STP(16);\n    int old;  // round 3b release diet: one release RMW instead of fence.sc + relaxed atomic\n"
            "    asm volatile(\"atom.release.gpu.global.add.s32 %0, [%1], 1;\\n\" : \"=r\"(old) : \"l\"(bc) : \"memory\");\n#else\n"
            "    __threadfence();\n    STP(16);\n    const int old = atomicAdd(bc, 1);\n#endif\n")
    # ---- D3 job-table dump (CTA 0, after routing and the WS ranges)
    t = rep(t, "  WS_JOIN();\n#endif\n#if OKC_WGS\n  if (tid < 32) {  // padded-row base",
            "  WS_JOIN();\n#if OKC_STPD\n  if (blockIdx.x == 0 && p.dbg) {  // round 3b D3: job -> pair table, once, write-only\n"
            "    unsigned long long* rd = p.dbg + gridDim.x * STP_W + 64 * 256;\n"
            "    const int nj = S.njF + S.njS, np = nj > 0 ? S.jS[nj - 1] + S.jC[nj - 1] : 0;\n"
            "    if (tid == 0) { rd[0] = (unsigned long long)S.njS; rd[1] = (unsigned long long)S.njF; rd[2] = (unsigned long long)np; }\n"
            "    for (int k = tid; k < nj && k < 64; k += NT) { rd[3 + k] = (unsigned long long)S.jS[k]; rd[67 + k] = (unsigned long long)S.jC[k]; }\n"
            "    for (int k = tid; k < np && k < 3072; k += NT) rd[131 + k] = (unsigned long long)(unsigned short)S.ent[k];\n  }\n#endif\n"
            "#endif\n#if OKC_WGS\n  if (tid < 32) {  // padded-row base")
    return t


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
REL = ("# round 3b variant (make_r3.py): Sonnet idea 2 = release diet in TINY / TINY2 / MID (preflight only)\n"
       "TINY_DEFINES, TINY2_DEFINES, MID_DEFINES = (tuple(d) + (\"-DOKC_RELDIET=1\",) for d in (TINY_DEFINES, TINY2_DEFINES, MID_DEFINES))")


def main():
    raw = open(SRC, "rb").read()
    assert hashlib.md5(raw).hexdigest() == STP_MD5, "round2/stp_c1b.py changed"
    t = probe3b(probe(raw.decode()))
    outs = {"r3_c1b.py": t, "r3_nw16.py": variant(t, "NW16", NW16), "r3_tg.py": variant(t, "TG", TG),
            "r3_rel.py": variant(t, "REL", REL)}
    for name, text in outs.items():
        p = os.path.join(HERE, name)
        open(p, "w", encoding="utf-8").write(text)
        print("wrote", os.path.relpath(p, ROOT), hashlib.md5(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
