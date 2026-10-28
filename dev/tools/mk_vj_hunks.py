#!/usr/bin/env python3
"""Build per-hunk lab files from the frozen vjeux bases. Does not write the frozen files.

MoE hunks (vs cand_vj_base.py): k1, fences (all six hard2 sites), fences_tma
(the four sites that sit on a TMA refill), coop, guards, gfence (global
generic-to-async proxy fence on the WGS xA/xB publication), nj0 (empty
local-routing chunk).
Attention hunks: k2 (page-index fence), k3 (cooperative launch attribute).

`python3 dev/tools/mk_vj_hunks.py` rewrites the original seven hunks.
`python3 dev/tools/mk_vj_hunks.py astra` writes only cand_vj_h_gfence.py and
cand_vj_h_nj0.py. Do not run the no-arg form while a job is reading the seven.

Required safety stays even if it costs time: K1, the consumer TMA fences,
the global proxy fence, and the nj==0 ranges. The guards hunk keeps a
dequantized FP32 weight cache; hard3 must not include it.
"""
from __future__ import annotations

import hashlib
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
MOE_BASE = ROOT / "problems/moe_w4a16/rebase/cand_vj_base.py"
MOE_HARD = ROOT / "problems/moe_w4a16/rebase/cand_vj_hard2.py"
ATTN_BASE = ROOT / "problems/attention_decode/rebase/cand_vj_base.py"
ATTN_HARD = ROOT / "problems/attention_decode/rebase/cand_vj_hard.py"

FROZEN_MD5 = {
    MOE_BASE: "2143fae2660f8e11e967b66b2cff6fdf",
    MOE_HARD: "4fdf3674fbad4ac4ddcbd160d08cc110",
    ATTN_BASE: "5c05547772c26067c09f69a5276f0a09",
    ATTN_HARD: "87b4ea6fd6bf4c6d5d80642be7d4565b",
}


def once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected 1 occurrence, found {n}")
    return text.replace(old, new, 1)


def between(text: str, start: str, end: str, label: str) -> str:
    i = text.find(start)
    if i < 0:
        raise SystemExit(f"{label}: start not found")
    j = text.find(end, i + len(start))
    if j < 0:
        raise SystemExit(f"{label}: end not found")
    if text.find(start, i + 1) != -1:
        raise SystemExit(f"{label}: start is not unique")
    return text[i : j + len(end)]


def note(text: str, old: str, lab: str) -> str:
    return once(text, old, lab, "header")


def rename_moe(text: str, tag: str) -> str:
    return once(text, "okc_moe_w4a16_v216x_", f"okc_moe_w4a16_v216{tag}_", f"moe name {tag}")


def rename_attn(text: str, tag: str) -> str:
    return once(text, "okc_attn_v298{tag}", f"okc_attn_v298{tag}{{tag}}", f"attn name {tag}")


MOE_HEADER_OLD = (
    "# Change vs that commit: this attribution header, the Apache-2.0 text below, and one\n"
    "# prepare_s print after prepare(). No kernel, launch, or numeric change.\n"
)
ATTN_HEADER_OLD = (
    "# Change vs that commit: this attribution header and the Apache-2.0 text below.\n"
    "# No kernel, launch, or numeric change. This file has no prepare(); prepare_s is the judge setup record.\n"
)


def apply_k1(text: str) -> str:
    old = '#define WS_JOIN() asm volatile("bar.sync 2, %0;\\n" ::"n"(NTL) : "memory")\n'
    new = '#define WS_JOIN() asm volatile("barrier.sync 2, %0;\\n" ::"n"(NTL) : "memory")\n'
    return once(text, old, new, "k1")


def fence_macro(hard: str) -> str:
    return between(
        hard,
        "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n#define FENCE_PROXY()",
        "#endif\n",
        "fence macro",
    )


def add_fence_macro(text: str, macro: str) -> str:
    old = (
        "constexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers\n"
        "#if OKC_WS || OKC_WGS\n"
    )
    new = (
        "constexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers\n"
        + macro
        + "#if OKC_WS || OKC_WGS\n"
    )
    return once(text, old, new, "fence macro insert")


def fence_sites(text: str, tma_only: bool) -> str:
    pairs = [
        (
            "    CTA_SYNC();  // slot sl fully consumed; partials visible\n"
            "    if (tid == 0) {\n"
            "      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }\n",
            "    FENCE_PROXY();  // every consumer lane, before this slot's TMA refill\n"
            "    CTA_SYNC();  // slot sl fully consumed; partials visible\n"
            "    if (tid == 0) {\n"
            "      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }\n",
            "fence skinny ring",
        ),
        (
            "    CTA_SYNC();  // slot sl fully consumed; partials visible\n#if !OKC_NOLOAD\n",
            "    FENCE_PROXY();  // every consumer lane, before this slot's TMA refill\n"
            "    CTA_SYNC();  // slot sl fully consumed; partials visible\n#if !OKC_NOLOAD\n",
            "fence noload",
        ),
        (
            "      CTA_SYNC();  // slot sl and the x stage consumed\n",
            "      FENCE_PROXY();  // every consumer lane, before this slot's TMA refill\n"
            "      CTA_SYNC();  // slot sl and the x stage consumed\n",
            "fence fat",
        ),
        (
            "    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n"
            "    CTA_SYNC();\n"
            "    if (tid == 0) {\n"
            "      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);\n"
            "      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);\n",
            "    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n"
            "    FENCE_PROXY();  // every consumer lane, before thread 0 refills this slot\n"
            "    CTA_SYNC();\n"
            "    if (tid == 0) {\n"
            "      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);\n"
            "      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);\n",
            "fence wsb",
        ),
    ]
    if not tma_only:
        pairs.extend([
            (
                "      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1\n"
                "    }\n"
                "#else\n"
                "    __syncwarp();\n"
                "    if (lane == 0) mbar_arrive1(S.wse + sl);  // this warp is done reading the slot\n",
                "      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1\n"
                "    }\n"
                "#else\n"
                "    FENCE_PROXY();  // every lane of this warp, before the empty arrive\n"
                "    __syncwarp();\n"
                "    if (lane == 0) mbar_arrive1(S.wse + sl);  // this warp is done reading the slot\n",
                "fence empty",
            ),
            (
                "      } else if (lane == 0) {\n"
                "        mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free\n"
                "      }\n",
                "      } else {\n"
                "        FENCE_PROXY();  // generic LDS of this weight stage retired before the empty arrive\n"
                "        __syncwarp();\n"
                "        if (lane == 0) mbar_arrive1(S.bars + BW_E + ws);  // codes and scales are in registers: weights slot free\n"
                "      }\n",
                "fence wgs",
            ),
        ])
    for old, new, label in pairs:
        text = once(text, old, new, label)
    return text


def apply_coop(text: str, hard: str) -> str:
    old = between(
        text,
        "  cudaStream_t st = at::cuda::getCurrentCUDAStream();\n  // large batches run the variant",
        "  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);\n",
        "base launch",
    )
    new = between(
        hard,
        "  cudaStream_t st = at::cuda::getCurrentCUDAStream();\n  // Cooperative launch:",
        "  else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);\n",
        "hard launch",
    )
    new = new.replace(
        "(prepare checks okc_occ and refuses the route otherwise). ",
        "(this hunk does not check occupancy). ",
        1,
    )
    return once(text, old, new, "coop splice")


def apply_guards(text: str, hard: str) -> str:
    occ = between(hard, "int64_t okc_occ() {\n", "         (coop ? (1ll << 48) : 0);\n}\n", "okc_occ")
    text = once(
        text,
        "\n}\n\n\n'''\n\nBW_SRC",
        "\n}\n\n" + occ + "\n\n'''\n\nBW_SRC",
        "insert okc_occ",
    )
    text = once(
        text,
        "void okc_set_pdl(int64_t on);\n'''",
        "void okc_set_pdl(int64_t on);\nint64_t okc_occ();\n'''",
        "cpp occ",
    )
    text = once(
        text,
        'functions=["okc_run", "okc_set_pdl"],',
        'functions=["okc_run", "okc_set_pdl", "okc_occ"],',
        "functions",
    )
    guards = between(
        hard,
        "# Scored shapes. A failure here aborts prepare. Other guarded M arm the torch fallback.\n",
        '        print("fallback_ms=none", flush=True)\n    del cache\n\n',
        "guard fns",
    )
    text = once(text, "\n\nMMAX = 384\n", "\n\n" + guards + "\nMMAX = 384\n", "insert guards")
    text = once(
        text,
        "    for d in mods:\n        _ext(d)\n    torch.cuda.synchronize()\n",
        "    for d in mods:\n        _ext(d)\n    _require_occupancy(state, mods)\n"
        "    _nearby_guards(state, weights)\n    torch.cuda.synchronize()\n",
        "prepare calls",
    )
    text = once(
        text,
        '    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]\n'
        '    ids = data["topk_ids"].to(torch.int32).contiguous()\n',
        '    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]\n'
        "    # Armed only for nearby M whose CUDA route failed the prepare guard. Scored M never land here.\n"
        '    if M in state.get("fallback_ms", ()):\n'
        "        return _fallback_dense(data, state)\n"
        '    ids = data["topk_ids"].to(torch.int32).contiguous()\n',
        "kernel fallback",
    )
    return text


def apply_k2(text: str) -> str:
    old = (
        "        if constexpr (TMAPG_ON) {\n"
        '          asm volatile("bar.sync 2, %0;\\n" ::"n"(NP) : "memory");   // slot x % PS is free for tile x + PS\n'
    )
    new = (
        "        if constexpr (TMAPG_ON) {\n"
        "          fence_proxy_async();   // NotPellew K2: page-index reads of slot x % PS before its refill\n"
        '          asm volatile("bar.sync 2, %0;\\n" ::"n"(NP) : "memory");   // slot x % PS is free for tile x + PS\n'
    )
    return once(text, old, new, "k2")


def apply_k3(text: str, hard: str) -> str:
    text = once(
        text,
        "}  // namespace\n\ntemplate <int L>\nvoid launch(",
        "}  // namespace\n\n"
        "// NotPellew attention hunk K3: grids that already set q.coop launch cooperatively.\n"
        "static int g_np_coopl = 0;\n\n"
        "template <int L>\nvoid launch(",
        "g_np_coopl decl",
    )
    old = between(
        text,
        "  if (!p.flat && cs > 1 && !clusters) kern = kn[0];",
        "    kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);\n  }\n}\n",
        "base attn launch",
    )
    new = between(
        hard,
        "  if (!p.flat && cs > 1 && !clusters) kern = kn[0];",
        "    kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);\n  }\n}\n",
        "hard attn launch",
    )
    text = once(text, old, new, "k3 launch")
    text = once(
        text,
        "  const bool pdl = ((tma >> 16) & 1) && major >= 9;   // programmatic dependent launch (off by default)\n"
        "  if (L == 1) launch<1>",
        "  const bool pdl = ((tma >> 16) & 1) && major >= 9;   // programmatic dependent launch (off by default)\n"
        "  g_np_coopl = major >= 9 ? 1 : 0;   // NotPellew K3\n"
        "  if (L == 1) launch<1>",
        "k3 set",
    )
    return text


def write(path: pathlib.Path, text: str) -> None:
    path.write_text(text)
    subprocess.check_call([sys.executable, "-m", "py_compile", str(path)])
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    try:
        shown = path.relative_to(ROOT)
    except ValueError:
        shown = path
    print(f"WROTE {shown} md5 {digest} bytes {path.stat().st_size}")


def apply_gfence(text: str) -> str:
    """Global generic->async proxy fence on the WGS xA/xB publication.

    Writers fence before the release (gather lanes before xready, kind-1
    epilogue lanes before doneAs). The TMA issuer fences after its acquire
    and before cp.async.bulk. This is not the shared::cta FENCE_PROXY.
    """
    macro = (
        "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n"
        "#define FENCE_PROXY_GLOBAL() asm volatile(\"fence.proxy.async.global;\\n\" ::: \"memory\")\n"
        "#else\n"
        "#define FENCE_PROXY_GLOBAL() do { } while (0)\n"
        "#endif\n"
    )
    text = once(
        text,
        "// x producer: one bulk copy per stage",
        macro + "// x producer: one bulk copy per stage",
        "gfence macro",
    )
    text = once(
        text,
        "      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }\n"
        "      uint64_t* bar = S.bars + BX_F + xs;\n",
        "      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }\n"
        "      FENCE_PROXY_GLOBAL();  // generic stores to xA/xB are visible to this TMA after the acquire\n"
        "      uint64_t* bar = S.bars + BX_F + xs;\n",
        "gfence issuer",
    )
    text = once(
        text,
        "  CTA_SYNC();\n"
        "  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)\n",
        "  FENCE_PROXY_GLOBAL();  // every gather lane, before the release of xready\n"
        "  CTA_SYNC();\n"
        "  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)\n",
        "gfence xA",
    )
    text = once(
        text,
        "  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);\n"
        '  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n'
        "  if (pd.kind == 1) {\n",
        "  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);\n"
        "  if (pd.kind == 1) FENCE_PROXY_GLOBAL();  // xB writers, before the release of doneAs\n"
        '  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n'
        "  if (pd.kind == 1) {\n",
        "gfence xB",
    )
    n = text.count("FENCE_PROXY_GLOBAL();")
    if n != 3:
        raise SystemExit(f"gfence call count {n}")
    if text.count("fence.proxy.async.global") != 1:
        raise SystemExit("gfence asm count")
    return text


def apply_nj0(text: str) -> str:
    """nj == 0: zero stage ranges before any S.jC read. Joins stay at the call sites."""
    text = once(
        text,
        "__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {\n"
        "  const int* pre = pb ? S.wcpB : S.wcp;\n",
        "__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {\n"
        "  if (nj <= 0) return 0;\n"
        "  const int* pre = pb ? S.wcpB : S.wcp;\n",
        "nj0 stage",
    )
    text = once(
        text,
        "__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {\n"
        "  const int nj = S.njF + S.njS;\n"
        "  wgs_prefix(S, nj);\n",
        "__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {\n"
        "  const int nj = S.njF + S.njS;\n"
        "  if (nj == 0) {\n"
        "    S.wgr[0] = S.wgr[1] = S.wgr[2] = S.wgr[3] = 0;\n"
        "    S.wtot = 0;\n"
        "    S.wtotB = 0;\n"
        "    return;\n"
        "  }\n"
        "  wgs_prefix(S, nj);\n",
        "nj0 ranges",
    )
    text = once(
        text,
        "__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {\n"
        "  const uint32_t tot = pb ? S.wtotB : S.wtot;\n"
        "  const int j = s >> (9 - pb);\n",
        "__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {\n"
        "  const uint32_t tot = pb ? S.wtotB : S.wtot;\n"
        "  if (tot == 0) return 0;\n"
        "  const int j = s >> (9 - pb);\n",
        "nj0 cta",
    )
    return text


def build_hard3(problem: str, parts: list[str], dest: pathlib.Path) -> None:
    """Stack selected hunks onto the base.

    MoE parts: k1, fences, fences_tma, coop, gfence, nj0, k2, k3.
    `guards` is rejected: that hunk stores dequantized FP32 weights across calls.
    """
    if problem == "moe":
        text = MOE_BASE.read_text()
        hard = MOE_HARD.read_text()
        if "fences" in parts and "fences_tma" in parts:
            raise SystemExit("pick fences or fences_tma, not both")
        if "guards" in parts:
            raise SystemExit("guards stores dequantized FP32 weights; fail prepare or dequant inside kernel_fn")
        if "k1" in parts:
            text = apply_k1(text)
        if "fences" in parts or "fences_tma" in parts:
            text = add_fence_macro(text, fence_macro(hard))
            text = fence_sites(text, tma_only="fences_tma" in parts and "fences" not in parts)
        if "gfence" in parts:
            text = apply_gfence(text)
        if "nj0" in parts:
            text = apply_nj0(text)
        if "coop" in parts:
            text = apply_coop(text, hard)
        if "fence.proxy.async.global" not in text or "if (nj == 0)" not in text:
            raise SystemExit("hard3 is missing the Astra global fence or the nj==0 ranges")
        if "fb_w13" in text or "fb_w2" in text or "fb_norm" in text:
            raise SystemExit("hard3 still has the FP32 fallback cache")
        lab = (
            "# hard3. Required: non-aligned WS_JOIN, consumer proxy fences, fence.proxy.async.global\n"
            "# on the WGS xA/xB publication, and nj==0 zero stage ranges. No FP32 weight cache.\n"
            "# Parts: "
            + ", ".join(parts)
            + ".\n"
        )
        text = note(text, MOE_HEADER_OLD, lab)
        text = rename_moe(text, "h3")
    elif problem == "attn":
        text = ATTN_BASE.read_text()
        ahard = ATTN_HARD.read_text()
        if "k2" in parts:
            text = apply_k2(text)
        if "k3" in parts:
            text = apply_k3(text, ahard)
        lab = "# hard3 lab file. Hunks kept: " + ", ".join(parts) + ". K5 is not applied. No prepare().\n"
        text = note(text, ATTN_HEADER_OLD, lab)
        text = rename_attn(text, "h3")
    else:
        raise SystemExit(problem)
    write(dest, text)
    for path, want in FROZEN_MD5.items():
        got = hashlib.md5(path.read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"FROZEN FILE WAS WRITTEN: {path} {got}")


def main() -> None:
    for path, want in FROZEN_MD5.items():
        got = hashlib.md5(path.read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"frozen file changed before generation: {path} {got}")
    moe = MOE_BASE.read_text()
    hard = MOE_HARD.read_text()
    attn = ATTN_BASE.read_text()
    ahard = ATTN_HARD.read_text()
    macro = fence_macro(hard)

    specs = {
        "cand_vj_h_k1.py": (
            "k1",
            "# Lab hunk, not a review file: base plus non-aligned WS_JOIN (barrier.sync 2, NTL).\n"
            "# No fences, no cooperative launch, no prepare guards.\n",
        ),
        "cand_vj_h_fences.py": (
            "fn",
            "# Lab hunk, not a review file: base plus the six hard2 consumer proxy fences.\n"
            "# WS_JOIN stays aligned. No cooperative launch, no prepare guards.\n",
        ),
        "cand_vj_h_fences_tma.py": (
            "ft",
            "# Lab hunk, not a review file: base plus the four proxy fences that sit on a TMA refill.\n"
            "# The empty-arrive fences (wse, WGS BW_E) are absent. WS_JOIN stays aligned.\n",
        ),
        "cand_vj_h_coop.py": (
            "co",
            "# Lab hunk, not a review file: base plus cudaLaunchAttributeCooperative on moe_fused.\n"
            "# No K1, no fences, no prepare occupancy or nearby guards.\n",
        ),
        "cand_vj_h_guards.py": (
            "gd",
            "# Lab hunk, not a review file: base plus prepare occupancy check and nearby guards.\n"
            "# Kernel launch stays the triple-chevron. Scored M must not take the fallback.\n",
        ),
    }
    outdir = MOE_BASE.parent
    bodies = {}
    bodies["cand_vj_h_k1.py"] = apply_k1(moe)
    bodies["cand_vj_h_fences.py"] = fence_sites(add_fence_macro(moe, macro), False)
    bodies["cand_vj_h_fences_tma.py"] = fence_sites(add_fence_macro(moe, macro), True)
    bodies["cand_vj_h_coop.py"] = apply_coop(moe, hard)
    bodies["cand_vj_h_guards.py"] = apply_guards(moe, hard)
    for name, (tag, lab) in specs.items():
        text = note(bodies[name], MOE_HEADER_OLD, lab)
        text = rename_moe(text, tag)
        if name == "cand_vj_h_k1.py" and 'barrier.sync 2, %0' not in text:
            raise SystemExit("k1 missing")
        if name.startswith("cand_vj_h_fences") and text.count("FENCE_PROXY();") < (4 if "tma" in name else 6):
            raise SystemExit(f"{name} fence count {text.count('FENCE_PROXY();')}")
        if name == "cand_vj_h_coop.py" and "cudaLaunchAttributeCooperative" not in text:
            raise SystemExit("coop missing")
        if name == "cand_vj_h_guards.py" and "_nearby_guards" not in text:
            raise SystemExit("guards missing")
        if "barrier.sync 2" in text and name != "cand_vj_h_k1.py":
            raise SystemExit(f"{name} unexpectedly has K1")
        write(outdir / name, text)

    attn_specs = {
        "cand_vj_h_k2.py": (
            "k2",
            "# Lab hunk, not a review file: base plus the K2 page-index fence_proxy_async.\n"
            "# Launch stays the triple-chevron. K5 is not applied. No prepare().\n",
            apply_k2(attn),
        ),
        "cand_vj_h_k3.py": (
            "k3",
            "# Lab hunk, not a review file: base plus K3 cooperative launch for grids that already set q.coop.\n"
            "# No K2 fence. K5 is not applied. No prepare().\n",
            apply_k3(attn, ahard),
        ),
    }
    adir = ATTN_BASE.parent
    for name, (tag, lab, body) in attn_specs.items():
        text = note(body, ATTN_HEADER_OLD, lab)
        text = rename_attn(text, tag)
        if name.endswith("k2.py") and "NotPellew K2" not in text:
            raise SystemExit("k2 missing")
        if name.endswith("k3.py") and text.count("cudaLaunchAttributeCooperative") != 1:
            raise SystemExit("k3 coop count")
        if name.endswith("k2.py") and "g_np_coopl" in text:
            raise SystemExit("k2 has k3")
        if name.endswith("k3.py") and "NotPellew K2" in text:
            raise SystemExit("k3 has k2")
        write(adir / name, text)

    for path, want in FROZEN_MD5.items():
        got = hashlib.md5(path.read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"FROZEN FILE WAS WRITTEN: {path} {got}")
    print("FROZEN_UNCHANGED")


# md5 of the hunks jobs 0154 and 0156 are reading. `astra` must not rewrite them.
QUEUED_HUNK_MD5 = {
    MOE_BASE.parent / "cand_vj_h_k1.py": "f073b8c52a1d8355d632e20c19589bf8",
    MOE_BASE.parent / "cand_vj_h_fences.py": "f04e0514ccebf705423c40ddc09a9920",
    MOE_BASE.parent / "cand_vj_h_fences_tma.py": "f9268ac8c0c4e3f10682cb07025acc22",
    MOE_BASE.parent / "cand_vj_h_coop.py": "0e497cd4fd3326396a3fa557d6ae1f82",
    MOE_BASE.parent / "cand_vj_h_guards.py": "a3c50b4969a8df086dc082c99476773c",
    ATTN_BASE.parent / "cand_vj_h_k2.py": "756a618baba346058df53550c5abecfa",
    ATTN_BASE.parent / "cand_vj_h_k3.py": "a9eeb7abda7c2e9dd27750adb9954bea",
}


def _assert_untouched() -> None:
    for path, want in {**FROZEN_MD5, **QUEUED_HUNK_MD5}.items():
        got = hashlib.md5(path.read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"file changed: {path} {got} wanted {want}")


def write_astra() -> None:
    """Write only the two Astra hunks. Leaves the queued seven files alone."""
    _assert_untouched()
    moe = MOE_BASE.read_text()
    specs = (
        (
            "cand_vj_h_gfence.py",
            "gf",
            "# Lab hunk, not a review file: base plus fence.proxy.async.global on the WGS\n"
            "# xA/xB publication (gather before xready, kind-1 epilogue before doneAs,\n"
            "# TMA issuer after its acquire). No K1, no shared fences, no coop, no guards.\n",
            apply_gfence(moe),
        ),
        (
            "cand_vj_h_nj0.py",
            "nj",
            "# Lab hunk, not a review file: base plus nj==0 zero stage ranges before any\n"
            "# S.jC read. Joins and the grid barrier stay at their call sites.\n"
            "# No K1, no fences, no coop, no guards.\n",
            apply_nj0(moe),
        ),
    )
    outdir = MOE_BASE.parent
    for name, tag, lab, body in specs:
        text = note(body, MOE_HEADER_OLD, lab)
        text = rename_moe(text, tag)
        if name.endswith("gfence.py"):
            if text.count("FENCE_PROXY_GLOBAL();") != 3 or "if (nj == 0)" in text:
                raise SystemExit("gfence hunk shape")
            if "barrier.sync 2" in text or "fb_w13" in text:
                raise SystemExit("gfence hunk has K1 or the FP32 cache")
        else:
            if "fence.proxy.async.global" in text or "if (nj <= 0) return 0" not in text:
                raise SystemExit("nj0 hunk shape")
            if "barrier.sync 2" in text or "fb_w13" in text:
                raise SystemExit("nj0 hunk has K1 or the FP32 cache")
        write(outdir / name, text)
    _assert_untouched()
    print("QUEUED_HUNKS_UNCHANGED")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "hard3":
        # python3 dev/tools/mk_vj_hunks.py hard3 moe k1,fences_tma,gfence,nj0 problems/.../cand_vj_hard3.py
        build_hard3(sys.argv[2], sys.argv[3].split(","), pathlib.Path(sys.argv[4]))
    elif len(sys.argv) > 1 and sys.argv[1] == "astra":
        write_astra()
    elif len(sys.argv) > 1:
        raise SystemExit("usage: mk_vj_hunks.py [astra | hard3 moe k1,gfence,nj0 PATH]")
    else:
        main()
