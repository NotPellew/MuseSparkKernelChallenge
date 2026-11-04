#!/usr/bin/env python3
"""Generate the M0 SGLang MoE port (serving Rank A) from the portable WGS MoE board file with Arm A.

    python3 -I serving/m0_20261103/make_port_m0.py            # writes out/, prints md5s
    python3 -I serving/m0_20261103/make_port_m0.py --check    # exit 1 if out/ is stale

Source: problems/moe_w4a16/smallt_onelayout_20261102/cand_wgs_armA.py (md5 feadf4d1..., asserted) = the MoE-board
portable WGS file pubbase_20261102/keell/cand_keell_p.py (4e48974e, judge 1c51e51c 2.1337) + Arm A (judge fdd88134
2.1570). Base: serving/sglang at commit a55ab7d ("Support Muse Spark Open"), read with `git show` (read-only).

Writes three artifacts (never touches the old rehearsal artifact or the serving/sglang working tree):
  out/      M0:  the body's own output rounding (bf16(acc * g) once per completed GEMM output)
  out_m0b/  M0b: the same plus stock Marlin's output rounding (bf16(acc), then x the BF16 global scale -> bf16),
            compiled in with -DOKC_MRND=1 by the serving tail only (the define defaults to 0 in the CUDA text)
  out_m0c/  M0c (round 7): M0b with stock's FIRST rounding taken at stock's own accumulator scale (2^-119 x true), i.e.
            on the BF16 subnormal grid below |acc| = 2^-7, exactly as stock Marlin's write() does (-DOKC_MRND=2; the
            okc_stock_first helper and two #if OKC_MRND == 2 epilogue branches). M0 and M0b are byte-identical to round 5.
each with overlay/python/sglang/srt/{layers/moe/muse_spark_fast_moe.py, environ.py, layers/muse_spark_fp4_moe.py,
layers/quantization/muse_spark_nvfp4_moe.py}, patch_<variant>.diff (git format against a55ab7d) and MD5SUMS.

What is copied, and how:
  * the license / provenance header of the source (its comment lines; the Apache-2.0 text travels with the code),
  * CUDA_SRC and CPP_SRC verbatim, except that asm operand lists longer than 400 characters (the patch rule) are
    wrapped at their commas (whitespace-only; asserted token-identical), and one serving fix in the LUT (non-PRMT)
    fat path: its sc1 lines behind OKC_NW == 8 (LUT_NW_OLD / LUT_NW_NEW, asserted exact-once and reversible),
  * the host helpers verbatim: model / chunk / WGS-scratch constants, build defines and feature flags, _ext (its
    load_inline name prefix becomes sgl_msfm_m0_, own build directories), the packing helpers, _inter_sentinel and
    _make_scratch. Not copied: prepare(), kernel_fn(), the board's TypedDicts, the MFAB / DIAG tooling, the BW and
    VAR (small-build) sources, and the board harness's per-thread context bind,
  * port_tail_m0.py next to this file: the SGLang side (prepare_layer / FastMoe / stock-boundary oracle).
Hooks: the c1b rehearsal's three sites, minus its layout switch (M0 has one layout).
"""
from __future__ import annotations

import difflib
import hashlib
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(ROOT, "problems/moe_w4a16/smallt_onelayout_20261102/cand_wgs_armA.py")
SRC_MD5 = "feadf4d131e9fd2d72dc5813c1e927a2"
TAIL = os.path.join(HERE, "port_tail_m0.py")
SGL = os.path.join(ROOT, "serving/sglang")
BASE_COMMIT = "a55ab7d"
OUTS = {"m0": os.path.join(HERE, "out"), "m0b": os.path.join(HERE, "out_m0b"), "m0c": os.path.join(HERE, "out_m0c")}
MODULE = "python/sglang/srt/layers/moe/muse_spark_fast_moe.py"
HOOKS = ("python/sglang/srt/environ.py", "python/sglang/srt/layers/muse_spark_fp4_moe.py",
         "python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py")
MAX_LINE = 400


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def once(text: str, old: str, new: str) -> str:
    n = text.count(old)
    assert n == 1, f"anchor matched {n} times: {old[:80]!r}"
    return text.replace(old, new)


def between(text: str, start: str, stop: str) -> str:
    """From the line that starts with `start` up to (not including) the line that starts with `stop`."""
    assert text.count("\n" + start) == 1, start
    i = text.index("\n" + start) + 1
    j = text.index("\n" + stop, i) + 1
    return text[i:j]


def block(text: str, start: str, end_line: str) -> str:
    """From the line starting with `start` through the first later line equal to `end_line`."""
    assert text.count("\n" + start) == 1, start
    i = text.index("\n" + start) + 1
    j = text.index("\n" + end_line + "\n", i) + len(end_line) + 2
    return text[i:j]


def wrap_long(line: str) -> list:
    """Split an over-long asm operand line at ', ' so every piece is <= 200 chars (same indentation)."""
    if len(line) <= MAX_LINE:
        return [line]
    indent = re.match(r"\s*", line).group(0)
    parts = line.strip().split(", ")
    out, cur = [], ""
    for k, p in enumerate(parts):
        piece = p + ("," if k < len(parts) - 1 else "")
        if cur and len(indent) + len(cur) + 1 + len(piece) > 200:
            out.append(indent + cur)
            cur = piece
        else:
            cur = piece if not cur else cur + " " + piece
    out.append(indent + cur)
    assert all(len(x) <= MAX_LINE for x in out), out
    assert re.sub(r"\s+", "", "".join(out)) == re.sub(r"\s+", "", line), line  # whitespace-only
    return out


# Serving fix (round 5): the board's LUT (non-PRMT) branch of fat_compute reads sc1, which is declared only for
# OKC_NW == 8; every serving build is OKC_NW = 16, so a full host + device compile of a LUT build fails ("sc1 is
# undefined", MEASURED on the H200 box and locally). The PRMT branch above it already guards its sc1 uses the same way.
# Device-only compiles (-cubin) never instantiate the template and pass, which is how the gap went unseen.
LUT_NW_OLD = ("    const int sh = (cc & 1) * 16;\n"
              "    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;\n"
              "    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;\n"
              "    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];\n"
              "    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];\n")
LUT_NW_NEW = ("    const int sh = (cc & 1) * 16;\n"
              "    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;\n"
              "    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];\n"
              "#if OKC_NW == 8  // serving fix: sc1 exists only with 8 warps, as in the PRMT branch above\n"
              "    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;\n"
              "    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];\n"
              "#endif\n")


def lut_nw_fix(cuda: str) -> str:
    """The LUT fat path's sc1 / sw1 / sg1 / sg81 lines behind OKC_NW == 8; asserted exact-once and reversible."""
    out = once(cuda, LUT_NW_OLD, LUT_NW_NEW)
    assert out.replace(LUT_NW_NEW, LUT_NW_OLD, 1) == cuda
    return out


MRND_DEF_ANCHOR = ("#define OKC_WGSDAI 1  // NotPellew Arm A (make_wgs_armA.py): a whole phase-A unit releases its doneA at its"
                   " segment end\n#endif\n")
MRND_DEF = ("#ifndef OKC_MRND\n#define OKC_MRND 0  // serving M0b only (-DOKC_MRND=1 from the SGLang tail): completed GEMM outputs"
            " rounded like stock Marlin\n#endif\n")
MRND_A_OLD = ("        const float gt = __bfloat162float(__float2bfloat16_rn(d4[h] * gsc));\n"
              "        const float up = __bfloat162float(__float2bfloat16_rn(d4[2 + h] * gsc));\n")
MRND_A_NEW = ("        const float gt = __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(d4[h])) * gsc));\n"
              "        const float up = __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(d4[2 + h])) * gsc));\n")
MRND_B_OLD = ("        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), __bfloat162float(__float2bfloat16_rn(d4[h] * gsc)) * w0);\n"
              "        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), __bfloat162float(__float2bfloat16_rn(d4[2 + h] * gsc)) * w1);\n")
MRND_B_NEW = ("        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(d4[h])) * gsc)) * w0);\n"
              "        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(d4[2 + h])) * gsc)) * w1);\n")
MRND_IF_A = ("#if OKC_MRND  // serving M0b: stock Marlin's write(): bf16(acc), then x the BF16 global scale -> bf16"
             " (d4 = acc * 2^-62, gsc = g * 2^62)\n")
MRND_IF_B = "#if OKC_MRND  // serving M0b: the completed down output rounded like stock Marlin (see phase A)\n"


def mrnd(cuda: str) -> str:
    """M0b's kernel text: M0's plus the OKC_MRND define and two #if OKC_MRND / #else <M0 lines> / #endif blocks in
    wgs_epi_tile (phase A gate/up, phase B y rows; the dead OKC_YBF branch is untouched). Token-level proof: taking
    every #else branch gives back M0's text byte for byte."""
    out = once(cuda, MRND_DEF_ANCHOR, MRND_DEF_ANCHOR + MRND_DEF)
    out = once(out, MRND_A_OLD, MRND_IF_A + MRND_A_NEW + "#else\n" + MRND_A_OLD + "#endif\n")
    out = once(out, MRND_B_OLD, MRND_IF_B + MRND_B_NEW + "#else\n" + MRND_B_OLD + "#endif\n")
    back = out.replace(MRND_DEF, "", 1)
    back = back.replace(MRND_IF_A + MRND_A_NEW + "#else\n" + MRND_A_OLD + "#endif\n", MRND_A_OLD, 1)
    back = back.replace(MRND_IF_B + MRND_B_NEW + "#else\n" + MRND_B_OLD + "#endif\n", MRND_B_OLD, 1)
    assert back == cuda, "M0b kernel text is not M0's plus the OKC_MRND blocks"
    assert all(len(ln) <= MAX_LINE for ln in out.split("\n"))
    return out


M0C_HELPER = (
    "#if OKC_MRND == 2  // serving M0c only (-DOKC_MRND=2): stock Marlin's FIRST rounding of a completed GEMM output. Stock\n"
    "// keeps its NVFP4 accumulator at 2^-119 x the true value (marlin_utils_fp4.py: global scale x 2^(126 - 7)) and its\n"
    "// write() rounds that FP32 value to BF16 there. Here d4 = acc x 2^-62 (dq4: e2m1 x 2^-126; scales e4m3 x 2^64), i.e.\n"
    "// 2^57 x stock's, so below |d4| = 2^-69 stock's BF16 is subnormal with quantum 2^-133 = 2^-76 here: rint(d4 x 2^76) x\n"
    "// 2^-76 (exact, round-to-nearest-even, no subnormal operand: FTZ-safe). Elsewhere M0b's rounding, so M0c == M0b bit for\n"
    "// bit wherever no completed GEMM output is below 2^-7 (true units).\n"
    "__device__ __forceinline__ float okc_stock_first(float v) {\n"
    "  return fabsf(v) < 0x1p-69f ? rintf(v * 0x1p76f) * 0x1p-76f : __bfloat162float(__float2bfloat16_rn(v));\n"
    "}\n"
    "#endif\n")
M0C_IF_A = ("#if OKC_MRND == 2  // serving M0c: stock's first rounding at its own 2^-119 scale (okc_stock_first), then x the"
            " BF16 global scale -> bf16\n")
M0C_A_NEW = ("        const float gt = __bfloat162float(__float2bfloat16_rn(okc_stock_first(d4[h]) * gsc));\n"
             "        const float up = __bfloat162float(__float2bfloat16_rn(okc_stock_first(d4[2 + h]) * gsc));\n")
M0C_IF_B = "#if OKC_MRND == 2  // serving M0c: the completed down output rounded like stock Marlin (see okc_stock_first)\n"
M0C_B_NEW = ("        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), __bfloat162float(__float2bfloat16_rn(okc_stock_first(d4[h]) * gsc)) * w0);\n"
             "        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), __bfloat162float(__float2bfloat16_rn(okc_stock_first(d4[2 + h]) * gsc)) * w1);\n")


def stock_first(cuda: str) -> str:
    """M0c's kernel text: M0b's plus the okc_stock_first helper and an #if OKC_MRND == 2 branch in front of each of M0b's
    two #if OKC_MRND blocks (which become #elif). Token-level proof: dropping the helper and the two M0c branches (the
    #elif back to #if) gives M0b's text byte for byte."""
    elif_a, elif_b = "#elif" + MRND_IF_A[3:], "#elif" + MRND_IF_B[3:]
    out = once(cuda, MRND_DEF, MRND_DEF + M0C_HELPER)
    out = once(out, MRND_IF_A, M0C_IF_A + M0C_A_NEW + elif_a)
    out = once(out, MRND_IF_B, M0C_IF_B + M0C_B_NEW + elif_b)
    back = out.replace(M0C_HELPER, "", 1)
    back = back.replace(M0C_IF_A + M0C_A_NEW + elif_a, MRND_IF_A, 1)
    back = back.replace(M0C_IF_B + M0C_B_NEW + elif_b, MRND_IF_B, 1)
    assert back == cuda, "M0c kernel text is not M0b's plus the OKC_MRND == 2 branches"
    assert all(len(ln) <= MAX_LINE for ln in out.split("\n"))
    return out


# M0c's tail: exact-once, reversible edits of port_tail_m0.py (applied for m0c only, so M0 / M0b stay byte-identical)
M0C_TAIL = (
    ("\n_STOCK_DOUBLE_ROUNDING = False\n", "\n_STOCK_DOUBLE_ROUNDING = True  # M0b, M0c\n"),
    ('_VARIANT = "m0b" if _STOCK_DOUBLE_ROUNDING else "m0"\n',
     '_VARIANT = "m0c"  # M0c (round 7): M0b + stock\'s first rounding at its own 2^-119 accumulator scale (-DOKC_MRND=2)\n'),
    ('+ (("-DOKC_MRND=1",) if _STOCK_DOUBLE_ROUNDING else ()))', '+ ("-DOKC_MRND=2",))'),
    ("        return _bf16(_bf16(acc) * gs.to(_ORACLE_DTYPE))\n", "        return _bf16(_stock_first(acc) * gs.to(_ORACLE_DTYPE))\n"),
    ("\n\ndef _oracle_gemm(a, codes, sf, gs) -> torch.Tensor:\n",
     "\n\ndef _stock_first(acc: torch.Tensor) -> torch.Tensor:\n"
     "    \"\"\"M0c: stock Marlin's FIRST rounding of a completed GEMM accumulator (block scales applied, true units), the\n"
     "    kernel's okc_stock_first: stock keeps the accumulator at 2^-119 x the true value and write() rounds it to BF16\n"
     "    there, so below |acc| = 2^-7 the BF16 value is subnormal: round half to even on the 2^-14 grid (true units).\n"
     "    Elsewhere the ordinary BF16 rounding.\"\"\"\n"
     "    return torch.where(acc.abs() < 2.0 ** -7, torch.round(acc * 2.0 ** 14) * 2.0 ** -14, _bf16(acc))\n"
     "\n\ndef _oracle_gemm(a, codes, sf, gs) -> torch.Tensor:\n"),
    ("*_SMALL_T, _STOCK_DOUBLE_ROUNDING, t_build", "*_SMALL_T, 2, t_build"),
)


def m0c_tail(tail: str) -> str:
    out = tail
    for old, new in M0C_TAIL:
        out = once(out, old, new)
    back = out
    for old, new in reversed(M0C_TAIL):
        back = once(back, new, old)
    assert back == tail, "M0c tail is not the tail plus the M0C_TAIL edits"
    return out


def build_module(variant: str):
    raw = open(SRC, "rb").read()
    assert md5(raw) == SRC_MD5, f"source changed: {md5(raw)}"
    src = raw.decode("utf-8")
    lines = src.split("\n")

    # 1. header: every comment line before the module docstring, minus the board's okc marker
    doc0 = lines.index('"""Routed experts (NVFP4 W4A16 MoE) as one persistent CUDA kernel.')
    header = [ln for ln in lines[1:doc0] if ln.startswith("#") and not ln.startswith("# okc:")]

    # 2. host constants: model shape .. ALT_SRCS (the board's diagnostics flags dropped)
    consts = between(src, "# ---------------------------------------------------------------- model shape",
                     "CUDA_SRC = r'''")
    diag = between(consts, "# ---------------------------------------------------------------- diagnostics",
                   "# Extension-point for out-of-tree experiments")
    consts = once(consts, diag, "")
    for name in ("DIAG", "MFAB", "_diag", "_gen_input", "BW_SRC", "VAR_SRC"):
        assert not re.search(rf"\b{name}\b", consts), name

    # 3. CUDA_SRC / CPP_SRC verbatim (long asm lines wrapped)
    cuda = block(src, "CUDA_SRC = r'''", "'''")
    cpp = block(src, "CPP_SRC = r'''", "'''")
    n_long = sum(1 for ln in cuda.split("\n") if len(ln) > MAX_LINE)
    cuda = "\n".join(x for ln in cuda.split("\n") for x in wrap_long(ln))
    assert "NotPellew Arm A" in cuda and "#define OKC_WGSDAI 1" in cuda
    cuda = lut_nw_fix(cuda)  # both variants: M0b's MRND proof below compares against this text
    if variant in ("m0b", "m0c"):
        cuda = mrnd(cuda)
    if variant == "m0c":
        cuda = stock_first(cuda)

    # 4. extension + packing helpers (_ext .. _wgs_on), with the port's own build-name prefix
    helpers = between(src, "# ------------------------------------------------------------------ extension",
                      "# ---------------------------------------------------------------------- setup")
    helpers = once(helpers, "name=f\"okc_moe_w4a16_ms{__import__('hashlib').sha1(src.encode()).hexdigest()[:8]}_{tag}_sm{arch}\"",
                   "name=f\"sgl_msfm_" + variant + "_{__import__('hashlib').sha1(src.encode()).hexdigest()[:8]}_{tag}_sm{arch}\"")
    scratch = between(src, "def _inter_sentinel(inter):",
                      "# ------------------------------------------------------------------ timed path")
    for name in ("def prepare(", "def kernel_fn(", "_mfab", "_bind_context"):
        assert name not in helpers + scratch, name

    tail = open(TAIL, encoding="utf-8").read()
    assert tail.startswith("# ==== PORT TAIL"), "port_tail_m0.py must start with its banner"
    if variant == "m0b":
        tail = once(tail, "\n_STOCK_DOUBLE_ROUNDING = False\n", "\n_STOCK_DOUBLE_ROUNDING = True  # M0b\n")
    if variant == "m0c":
        tail = m0c_tail(tail)

    title = {"m0b": "M0b: + stock Marlin's output rounding",
             "m0c": "M0c: + stock Marlin's output rounding, its first rounding at stock's own 2^-119 accumulator scale"}.get(variant, "M0")
    doc = (
        f'"""Muse Spark routed experts on the portable WGS NVFP4 W4A16 kernel (one EP rank: 32 local experts), {title}.\n'
        "\n"
        "Generated by serving/m0_20261103/make_port_m0.py from the muse_moe_w4a16 board file\n"
        f"problems/moe_w4a16/smallt_onelayout_20261102/cand_wgs_armA.py (md5 {SRC_MD5}); do not edit by hand.\n"
        "The CUDA and the packing helpers are the board file's (plus one fix: the LUT fat path's sc1 lines behind\n"
        "OKC_NW == 8, so LUT builds compile with OKC_NW = 16); prepare_layer() / FastMoe at the end are the\n"
        "SGLang side. One NVFP4 bank per layer, only permuted (bit/byte moves, never requantized); completed\n"
        "GEMM outputs are rounded to BF16 where stock rounds them (gate/up, SiLU product, down).\n"
        '"""\n'
    )
    imports = (
        "from __future__ import annotations\n\n"
        "import hashlib\n"
        "import importlib.machinery\n"
        "import importlib.util\n"
        "import json\n"
        "import logging\n"
        "import os\n"
        "import signal\n"
        "import subprocess\n"
        "import sys\n"
        "import threading\n"
        "import time\n"
        "from typing import Optional\n\n"
        "import torch\n"
        "from torch.utils.cpp_extension import load_inline\n\n"
        "logger = logging.getLogger(__name__)\n\n"
    )
    one_bank = "# One WGS bank per layer (B3): no skinny builds or their layouts.\nTINY_DEFINES = TINY2_DEFINES = MID_DEFINES = ()\n"
    out = ("\n".join(header) + "\n\n" + doc + "\n" + imports + "\n" + consts + "\n" + cuda + "\n" + cpp + "\n"
           + helpers + "\n" + scratch + "\n" + one_bank + "\n\n" + tail)
    out = re.sub(r"\n{4,}", "\n\n\n", out)
    if not out.endswith("\n"):
        out += "\n"
    bad = [i + 1 for i, ln in enumerate(out.split("\n")) if len(ln) > MAX_LINE]
    assert not bad, bad
    compile(out, MODULE, "exec")  # syntax only
    return out, n_long


ENV_ANCHOR = "    SGLANG_MUSE_FLYDSL_DECODE = EnvBool(False)\n"
ENV_ADD = ("    # Run the NVFP4 routed experts on layers/moe/muse_spark_fast_moe.py instead of Marlin\n"
           "    # (--moe-runner-backend marlin only); a layer that fails its load-time checks keeps Marlin.\n"
           "    SGLANG_ENABLE_MUSE_SPARK_FAST_MOE = EnvBool(True)\n"
           "    # Fast MoE, WGS Arm A (a whole phase-A unit publishes its readiness at its segment end) for\n"
           "    # kernel chunks outside / inside 4..32 tokens; False builds the deferred protocol. Read once\n"
           "    # per process at the first prepared layer.\n"
           "    SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A = EnvBool(True)\n"
           "    SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A_SMALL_T = EnvBool(False)\n")
FP4_INIT = "        self.helion_verify_bank = None\n"
FP4_INIT_ADD = ("        # Set at load by MuseSparkNvFp4FusedMoEMethod when the fast MoE takes this layer.\n"
                "        self.fast_moe = None\n")
FP4_FWD = ("        if pre_expert_norm is not None:\n"
           "            hidden_states = pre_expert_norm(hidden_states)\n"
           "        expert_outputs, local_topk_ids = self._marlin_expert_outputs(\n")
FP4_FWD_NEW = ("        if pre_expert_norm is not None:\n"
               "            hidden_states = pre_expert_norm(hidden_states)\n"
               "        if self.fast_moe is not None:\n"
               "            # Folds the post-expert norm and the top-k sum; the Marlin weights were never built.\n"
               "            return self.fast_moe.forward(\n"
               "                hidden_states=hidden_states,\n"
               "                topk_ids=topk_ids,\n"
               "                topk_weights=topk_scores,\n"
               "                post_expert_norm=post_expert_norm,\n"
               "            )\n"
               "        expert_outputs, local_topk_ids = self._marlin_expert_outputs(\n")
Q_IMPORT = "import torch\n\nfrom sglang.srt.layers import muse_spark_expert_tp as expert_tp\n"
Q_IMPORT_NEW = ("import torch\n\nfrom sglang.srt.environ import envs\n"
                "from sglang.srt.layers import muse_spark_expert_tp as expert_tp\n")
Q_HOOK = ("    def _process_weights_for_marlin(self, layer):\n"
          "        for alias, native in self._MARLIN_PARAM_ALIASES:\n")
Q_HOOK_NEW = ("    def _process_weights_for_marlin(self, layer):\n"
              "        if envs.SGLANG_ENABLE_MUSE_SPARK_FAST_MOE.get():\n"
              "            from sglang.srt.layers.moe import muse_spark_fast_moe\n"
              "\n"
              "            # Must run before the Marlin repack: it reads the checkpoint layout.\n"
              "            fast_moe = muse_spark_fast_moe.prepare_layer(\n"
              "                layer, group_size=self.quant_config.group_size\n"
              "            )\n"
              "            if fast_moe is not None:\n"
              "                layer.fast_moe = fast_moe\n"
              "                # fast_moe owns the permuted bank; free the checkpoint layout.\n"
              "                for _, native in self._MARLIN_PARAM_ALIASES:\n"
              "                    del layer._parameters[native]\n"
              "                return None\n"
              "        for alias, native in self._MARLIN_PARAM_ALIASES:\n")


def base_file(path: str) -> str:
    return subprocess.run(["git", "-C", SGL, "show", f"{BASE_COMMIT}:{path}"], check=True, capture_output=True,
                          text=True).stdout


def build_hooks() -> dict:
    env, fp4, q = (base_file(p) for p in HOOKS)
    return {HOOKS[0]: once(env, ENV_ANCHOR, ENV_ANCHOR + ENV_ADD),
            HOOKS[1]: once(once(fp4, FP4_INIT, FP4_INIT + FP4_INIT_ADD), FP4_FWD, FP4_FWD_NEW),
            HOOKS[2]: once(once(q, Q_IMPORT, Q_IMPORT_NEW), Q_HOOK, Q_HOOK_NEW)}


def blob(text: str) -> str:
    data = text.encode("utf-8")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()[:7]


def file_diff(path: str, old: str, new: str) -> str:
    a = old.splitlines(keepends=True) if old else []
    b = new.splitlines(keepends=True)
    body = "".join(difflib.unified_diff(a, b, fromfile=f"a/{path}" if old else "/dev/null", tofile=f"b/{path}", n=3))
    assert body.endswith("\n") and "\\ No newline" not in body
    head = f"diff --git a/{path} b/{path}\n"
    head += f"index {blob(old)}..{blob(new)} 100644\n" if old else f"new file mode 100644\nindex 0000000..{blob(new)}\n"
    return head + body


def artifact(variant: str) -> dict:
    module, n_long = build_module(variant)
    files = dict(build_hooks())
    files[MODULE] = module
    patch = "".join(file_diff(p, base_file(p) if p != MODULE else "", files[p]) for p in (*HOOKS, MODULE))
    outputs = {os.path.join("overlay", p): t for p, t in files.items()}
    outputs[f"patch_{variant}.diff"] = patch
    sums = "".join(f"{md5(t.encode())}  {name}\n" for name, t in sorted(outputs.items()))
    sums += f"{SRC_MD5}  source {os.path.relpath(SRC, ROOT)}\n{md5(open(TAIL, 'rb').read())}  tail {os.path.relpath(TAIL, ROOT)}\n"
    sums += f"{md5(open(os.path.abspath(__file__), 'rb').read())}  generator {os.path.relpath(os.path.abspath(__file__), ROOT)}\n"
    outputs["MD5SUMS"] = sums
    nonascii = sum(1 for ln in module.split("\n") if any(ord(c) > 127 for c in ln))
    print(f"[{variant}] module: {len(module.encode())} B, {module.count(chr(10))} lines, md5 {md5(module.encode())}, "
          f"{n_long} asm lines wrapped, {nonascii} non-ASCII lines; patch {len(patch.encode())} B, md5 {md5(patch.encode())}")
    return outputs


def main() -> int:
    stale = []
    for variant, out_dir in OUTS.items():
        outputs = artifact(variant)
        if "--check" in sys.argv:
            stale += [os.path.join(out_dir, n) for n, t in outputs.items() if not os.path.exists(os.path.join(out_dir, n))
                      or open(os.path.join(out_dir, n), encoding="utf-8").read() != t]
            continue
        for name, text in outputs.items():
            path = os.path.join(out_dir, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        print(outputs["MD5SUMS"], end="")
    if "--check" in sys.argv:
        print("out/, out_m0b/ and out_m0c/ up to date" if not stale else f"STALE: {stale}")
        return 1 if stale else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
