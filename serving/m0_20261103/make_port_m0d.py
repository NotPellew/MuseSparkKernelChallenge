#!/usr/bin/env python3
"""Generate M0d (round 13, T3's decision): M0c + a fixed-order (bit-repeatable) stream-K merge, behind -DOKC_DET=1.

    python3 -I serving/m0_20261103/make_port_m0d.py            # writes out_m0d/, prints md5s
    python3 -I serving/m0_20261103/make_port_m0d.py --check    # exit 1 if out_m0d/ is stale

Base: the FROZEN M0c artifact. This generator imports make_port_m0.py (unchanged, 7f6ef41d) by path, regenerates M0c
with it and asserts the result equals out_m0c/ byte for byte (module 52478b9e, patch e5e50ca0); M0c stays the fallback
and the control arm, and make_port_m0.py / out/ / out_m0b/ / out_m0c/ are never written. M0d = M0c's module plus
exact-once, reversible edits (asserted here; proven again on the generated files by tests/m0d_token_proof.py):
  CUDA  DET_DEF     the OKC_DET define (default 0); under #if OKC_DET the counter layout and the add.rn.ftz.f32 helper,
                    after M0c's okc_stock_first block
        DET_SHARE   wgs_seg, under #if OKC_DET: a MIDDLE share of a split unit (neither stage 0 nor stage 15) stores its
                    FP32 partial into its own CTA's fixup slot (plain st.global.cg.v4.f32) and adds its presence bit to
                    its stage count; the first / last shares keep M0c's red.add (two adds onto +0 commute bit for bit)
        DET_FLUSH   wgs_flush: #if OKC_DET / #else <M0c> / #endif. M0c's count protocol on the low bits; without middle
                    shares M0c's merge loop (copied from M0c's text); with them, M0c's slot, then every middle slot from
                    k = 1 up (add.rn.ftz.f32), each slot re-zeroed (M0c's invariant: every fixup slot zero between uses)
        DET_CHECK   okc_run, under #if OKC_DET: the grid must be below WGS_SLOTS (a middle share's slot is its CTA's)
  Python            the docstring title, the build-name prefix, the tail's variant name, its -DOKC_DET=1 define, the
                    SM-count refusal (more SMs than fixup slots -> stock) and one log word. No extra scratch.
With -DOKC_DET=0 every OKC_DET block drops out and the CUDA text compiles to M0c's device code (preflight: IDENTICAL).
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "out_m0d")
M0C_DIR = os.path.join(HERE, "out_m0c")
M0C_MODULE_MD5 = "52478b9e2cb8161ff7a35a3ddf0698f2"
M0C_PATCH_MD5 = "e5e50ca09275fbea44f8acd5ab5e54a3"

_spec = importlib.util.spec_from_file_location("make_port_m0_base", os.path.join(HERE, "make_port_m0.py"))
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)
MODULE = gen.MODULE
MAX_LINE = gen.MAX_LINE

# ---------------------------------------------------------------------------------------------- CUDA edits
DET_ANCHOR = gen.M0C_HELPER   # M0c's okc_stock_first block (#if OKC_MRND == 2 ... #endif); DET_DEF goes right after it
DET_DEF = (
    "#ifndef OKC_DET\n"
    "#define OKC_DET 0  // serving M0d only (-DOKC_DET=1 from the SGLang tail): a fixed-order (bit-repeatable) stream-K merge\n"
    "#endif\n"
    "#if OKC_DET  // serving M0d. M0c sums a split unit's FP32 partials with red.add in ARRIVAL order: two shares commute\n"
    "// bit for bit ((+0 + a) + b == (+0 + b) + a, round-to-nearest with flush-to-zero), three or more do not. M0d keeps\n"
    "// M0c's red.add for a unit's FIRST share (it holds stage 0) and LAST share (stage 15) and stores every MIDDLE share\n"
    "// (neither: its CTA's range lies inside the unit, so that CTA has no other segment and holds no stage 0 in this\n"
    "// phase: its own fixup slot is no red.add target) into its own CTA's slot with plain stores. A middle share's count\n"
    "// release adds nst + 2^(WGS_DETB + k), k = its CTA - the unit's first-stage CTA (1 <= k <= 11 for grid < WGS_SLOTS):\n"
    "// the low WGS_DETB bits still count stages (16 = all in), bit WGS_DETB + k marks middle share k. The finisher reads\n"
    "// M0c's slot (first + last), then adds the marked middle slots from k = 1 up with add.rn.ftz.f32 (red.add.f32's\n"
    "// rounding and flush-to-zero) and re-zeroes every slot it read: a fixed order. Without middle shares (every unit\n"
    "// of <= 2 shares) the merge is M0c's code: M0d == M0c bit for bit there.\n"
    "constexpr int WGS_DETB = 5;                    // stage-count bits of a fixup counter (a unit has 16 stages)\n"
    "constexpr int WGS_DETC = (1 << WGS_DETB) - 1;  // the stage-count field\n"
    "__device__ __forceinline__ float det_add(float a, float b) {\n"
    "  float r;\n"
    "  asm(\"add.rn.ftz.f32 %0, %1, %2;\" : \"=f\"(r) : \"f\"(a), \"f\"(b));\n"
    "  return r;\n"
    "}\n"
    "#endif\n")

SHARE_OLD = (
    "    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;\n"
    "#pragma unroll\n"
    "    for (int nt = 0; nt < NTT; ++nt)\n"
    "      asm volatile(\"red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\\n\" ::\"l\"(fb + nt * 512), \"f\"(d[nt][0]), \"f\"(d[nt][1]),\n"
    "                   \"f\"(d[nt][2]), \"f\"(d[nt][3]) : \"memory\");\n"
    "    // kind 3: this share finishes the unit (designated finisher, OKC_WGSDFIN): phase A the share holding stage 15,\n"
    "    // phase B the one holding stage 0\n"
    "    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};\n")
SHARE_NEW = (
    "#if OKC_DET  // serving M0d: a middle share's partial into its own CTA's slot (plain stores), its presence bit in nst\n"
    "    if (s0 > 0 && s1 < 16) {\n"
    "      float* fb = wgs_fix(p, PB) + (size_t)((int)blockIdx.x * 4 + wg) * WGS_FIXW + wt * 4;\n"
    "#pragma unroll\n"
    "      for (int nt = 0; nt < NTT; ++nt)\n"
    "        asm volatile(\"st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};\\n\" ::\"l\"(fb + nt * 512), \"f\"(d[nt][0]), \"f\"(d[nt][1]),\n"
    "                     \"f\"(d[nt][2]), \"f\"(d[nt][3]) : \"memory\");\n"
    "      pd = WgsPend{2, u, slot, s1 - s0 + (1 << (WGS_DETB + (int)blockIdx.x - slot))};  // never a designated finisher\n"
    "      return;\n"
    "    }\n"
    "#endif\n" + SHARE_OLD)

FLUSH_START = "  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase\n"
FLUSH_END = "  if (wt == 0) *fc = 0;\n"
FLUSH_DET = (
    "#if OKC_DET  // serving M0d: M0c's count protocol on the low WGS_DETB bits; the high bits name the middle shares\n"
    "  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase\n"
    "  unsigned mid;  // the present middle shares: bit k = share k (bit 0, the first share, is never a middle one)\n"
    "  if constexpr (DF) {\n"
    "  if (pd.kind == 2) {\n"
    "    if (wt == 0) asm volatile(\"red.release.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(fc), \"r\"(pd.nst) : \"memory\");\n"
    "    pd.kind = 0;\n"
    "    return;\n"
    "  }\n"
    "  if (wt == 0) {\n"
    "    int v;\n"
    "    while (((v = ld_acquire(fc)) & WGS_DETC) < 16 - pd.nst) __nanosleep(32);\n"
    "    S.wglast[wg] = v >> WGS_DETB;\n"
    "  }\n"
    "  asm volatile(\"bar.sync %0, 128;\\n\" ::\"r\"(3 + wg) : \"memory\");\n"
    "  mid = (unsigned)S.wglast[wg];\n"
    "  pd.kind = 0;\n"
    "  } else {\n"
    "  if (wt == 0) {\n"
    "    int old;\n"
    "    asm volatile(\"atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n\" : \"=r\"(old) : \"l\"(fc), \"r\"(pd.nst) : \"memory\");\n"
    "    const int nv = old + pd.nst;\n"
    "    S.wglast[wg] = (nv & WGS_DETC) == 16 ? ((nv >> WGS_DETB) | 1) : 0;  // bit 0 marks the finisher\n"
    "  }\n"
    "  asm volatile(\"bar.sync %0, 128;\\n\" ::\"r\"(3 + wg) : \"memory\");\n"
    "  const unsigned last = (unsigned)S.wglast[wg];\n"
    "  pd.kind = 0;\n"
    "  if (!last) return;\n"
    "  mid = last & ~1u;\n"
    "  }\n"
    "  asm volatile(\"fence.acq_rel.gpu;\\n\" ::: \"memory\");\n"
    "  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;\n"
    "  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;\n"
    "  if (!mid) {  // <= 2 shares: M0c's merge, unchanged\n"
    "@@M0C_LOOP@@"
    "  } else {  // >= 3 shares: first + last (M0c's slot), then each middle share from k = 1 up; one n-tile at a time\n"
    "  for (int nt = 0; nt < ntt; ++nt) {\n"
    "    const float4 v = __ldcg(reinterpret_cast<const float4*>(fb + nt * 512));\n"
    "    *reinterpret_cast<float4*>(fb + nt * 512) = make_float4(0.f, 0.f, 0.f, 0.f);\n"
    "    float d4[4] = {v.x, v.y, v.z, v.w};\n"
    "#pragma unroll 1\n"
    "    for (unsigned m = mid; m; m &= m - 1) {\n"
    "      float* mb = wgs_fix(p, PB) + (size_t)((pd.slot + __ffs((int)m) - 1) * 4 + wg) * WGS_FIXW + wt * 4 + nt * 512;\n"
    "      const float4 w4 = __ldcg(reinterpret_cast<const float4*>(mb));\n"
    "      *reinterpret_cast<float4*>(mb) = make_float4(0.f, 0.f, 0.f, 0.f);  // M0c's invariant: every fixup slot zero\n"
    "      d4[0] = det_add(d4[0], w4.x); d4[1] = det_add(d4[1], w4.y); d4[2] = det_add(d4[2], w4.z); d4[3] = det_add(d4[3], w4.w);\n"
    "    }\n"
    "    wgs_epi_tile<PB>(p, S, j, r16, nt, d4);\n"
    "  }\n"
    "  }\n"
    "#else\n")

CHECK_OLD = ("  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,\n"
             "              \"OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])\");\n")
CHECK_NEW = CHECK_OLD + (
    "#if OKC_DET  // serving M0d: a middle share's slot is its CTA's: every CTA index must have one (and k fits the counter)\n"
    "  TORCH_CHECK(grid >= 1 && grid < okc::WGS_SLOTS, \"OKC_DET: the grid must be below WGS_SLOTS (one fixup slot per CTA)\");\n"
    "#endif\n")


def cuda_det(cuda: str) -> str:
    """M0d's CUDA text: M0c's plus DET_DEF, one #if OKC_DET insertion in wgs_seg (DET_SHARE), the wgs_flush region as
    #if OKC_DET <DET> #else <M0c's text> #endif (whose <= 2-share branch is M0c's merge loop, copied from M0c's text
    here) and the DET_CHECK insertion. Token-level proof: dropping DET_DEF, the two insertions and the #if OKC_DET
    branch of the flush (with its #else / #endif) gives M0c's text byte for byte."""
    out = gen.once(cuda, DET_ANCHOR, DET_ANCHOR + DET_DEF)
    out = gen.once(out, SHARE_OLD, SHARE_NEW)
    assert out.count(FLUSH_START) == 1 and out.count(FLUSH_END) == 1, "flush anchors"
    i = out.index(FLUSH_START)
    k = out.index(FLUSH_END, i)
    flush_old = out[i:k]
    assert "red.release.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(fc), \"r\"(pd.nst)" in flush_old, "M0c's count release"
    li = flush_old.index("  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {\n")
    lj = flush_old.index("\n  }\n", li) + len("\n  }\n")
    m0c_loop = flush_old[li:lj]
    assert m0c_loop.count("wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);") == 1 and flush_old.endswith(m0c_loop), "M0c's loop"
    det = FLUSH_DET.replace("@@M0C_LOOP@@", m0c_loop, 1)
    out = out[:i] + det + flush_old + "#endif\n" + out[k:]
    out = gen.once(out, CHECK_OLD, CHECK_NEW)
    back = out.replace(DET_DEF, "", 1).replace(SHARE_NEW, SHARE_OLD, 1).replace(det + flush_old + "#endif\n", flush_old, 1)
    back = back.replace(CHECK_NEW, CHECK_OLD, 1)
    assert back == cuda, "M0d kernel text is not M0c's plus the OKC_DET blocks"
    assert all(len(ln) <= MAX_LINE for ln in out.split("\n"))
    return out


# ---------------------------------------------------------------------------------------------- Python edits
PY_EDITS = (  # (M0c text, M0d text): each exactly once in M0c's module (outside CUDA_SRC), reversible
    ("M0c: + stock Marlin's output rounding, its first rounding at stock's own 2^-119 accumulator scale.",
     "M0d: M0c (stock Marlin's output rounding, its first rounding at stock's own 2^-119 accumulator scale) + a "
     "deterministic stream-K merge (-DOKC_DET=1)."),
    ('name=f"sgl_msfm_m0c_', 'name=f"sgl_msfm_m0d_'),
    ('_VARIANT = "m0c"  # M0c (round 7): M0b + stock\'s first rounding at its own 2^-119 accumulator scale (-DOKC_MRND=2)\n',
     '_VARIANT = "m0d"  # M0d (round 13): M0c + the share-order stream-K merge (-DOKC_MRND=2 -DOKC_DET=1)\n'),
    ('+ ("-DOKC_MRND=2",))', '+ ("-DOKC_MRND=2", "-DOKC_DET=1"))'),
    ('        return "needs an SM90 device (the WGS build is sm_90a wgmma)"\n',
     '        return "needs an SM90 device (the WGS build is sm_90a wgmma)"\n'
     '    if torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count >= WGS_SLOTS:\n'
     '        return f"M0d: more than {WGS_SLOTS - 1} SMs (CTAs) for its per-CTA stream-K slots"\n'),
    ('"stock_rounding=%d, build %.1fs', '"stock_rounding=%d det=1, build %.1fs'),
)


def module_det(m0c: str) -> str:
    head = "\nCUDA_SRC = r'''\n"
    i = m0c.index(head) + len(head)
    j = m0c.index("\n'''\n", i)
    out = m0c[:i] + cuda_det(m0c[i:j]) + m0c[j:]
    for old, new in PY_EDITS:
        assert m0c.count(old) == 1 and m0c.index(old) not in range(i, j), old[:70]
        out = gen.once(out, old, new)
    back = out
    for old, new in reversed(PY_EDITS):
        back = gen.once(back, new, old)
    hi = back.index(head) + len(head)
    hj = back.index("\n'''\n", hi)
    back = back[:hi] + m0c[i:j] + back[hj:]
    assert back == m0c, "M0d module is not M0c's plus the listed edits"
    assert all(len(ln) <= MAX_LINE for ln in out.split("\n"))
    compile(out, MODULE, "exec")
    return out


def artifact() -> dict:
    base = gen.artifact("m0c")   # M0c regenerated by the frozen generator ...
    for name, text in base.items():   # ... must be the frozen out_m0c/ byte for byte
        with open(os.path.join(M0C_DIR, name), encoding="utf-8") as fh:
            assert fh.read() == text, f"regenerated M0c {name} differs from out_m0c/"
    m0c = base[os.path.join("overlay", MODULE)]
    assert gen.md5(m0c.encode()) == M0C_MODULE_MD5 and gen.md5(base["patch_m0c.diff"].encode()) == M0C_PATCH_MD5
    module = module_det(m0c)
    files = dict(gen.build_hooks())
    files[MODULE] = module
    patch = "".join(gen.file_diff(p, gen.base_file(p) if p != MODULE else "", files[p]) for p in (*gen.HOOKS, MODULE))
    outputs = {os.path.join("overlay", p): t for p, t in files.items()}
    outputs["patch_m0d.diff"] = patch
    sums = "".join(f"{gen.md5(t.encode())}  {name}\n" for name, t in sorted(outputs.items()))
    sums += f"{M0C_MODULE_MD5}  base M0c module serving/m0_20261103/out_m0c/overlay/{MODULE}\n"
    for label, path in (("generator", os.path.abspath(__file__)), ("base generator", os.path.join(HERE, "make_port_m0.py")),
                        ("tail", gen.TAIL)):
        sums += f"{gen.md5(open(path, 'rb').read())}  {label} {os.path.relpath(path, ROOT)}\n"
    outputs["MD5SUMS"] = sums
    nonascii = sum(1 for ln in module.split("\n") if any(ord(c) > 127 for c in ln))
    print(f"[m0d] module: {len(module.encode())} B, {module.count(chr(10))} lines, md5 {gen.md5(module.encode())}, "
          f"{nonascii} non-ASCII lines; patch {len(patch.encode())} B, md5 {gen.md5(patch.encode())}")
    return outputs


def main() -> int:
    outputs = artifact()
    if "--check" in sys.argv:
        stale = [n for n, t in outputs.items() if not os.path.exists(os.path.join(OUT, n))
                 or open(os.path.join(OUT, n), encoding="utf-8").read() != t]
        print("out_m0d/ up to date" if not stale else f"STALE: {stale}")
        return 1 if stale else 0
    for name, text in outputs.items():
        path = os.path.join(OUT, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    print(outputs["MD5SUMS"], end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
