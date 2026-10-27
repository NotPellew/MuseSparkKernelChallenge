"""Compare the sm_90 SASS of two sets of CUDA sources, kernel by kernel (MoE package; adapted from the attention package's tool).

Both sides are built exactly like the judge builds the board file: torch.utils.cpp_extension.load_inline with
`-O3 -std=c++20 -gencode=arch=compute_90,code=sm_90 --expt-relaxed-constexpr -lineinfo` and TORCH_CUDA_ARCH_LIST=9.0 (the board
targets sm_90, NOT sm_90a; no GPU is needed to compile; nothing is launched). The cubin inside
each extension .so is disassembled with `cuobjdump -sass`, split per kernel, and the instruction streams are compared.

  * "strict":      the instruction text AND the 128-bit encodings are identical (the kernels are the same binary code).
  * "text":        the instruction text is identical (labels, registers, immediates, constant-bank offsets).
  * "param-normalised": identical after replacing each constant-bank kernel-parameter offset c[0x0][0x210 + o] by the
                   NAME of the Params field at byte offset o (computed from the struct definition of that side's
                   source). This is the comparison that stays meaningful when dead fields of a Params struct are removed
                   (the offsets of the fields behind them shift).

usage:
  python sass_compare.py --board SRC.cu [SRC.cu ...] --clean SRC.cu [SRC.cu ...] --pairs PAIRS.txt [--workdir DIR]
                         [--board-include DIR...] [--clean-include DIR...] [--nvcc] [--cflags "..."]

`--board` / `--clean` are the CUDA sources (concatenated in the order given, the way load_inline concatenates its
cuda_sources); --clean-include / --board-include are -I directories (headers are part of the build's identity). --nvcc builds
with plain `nvcc -arch=sm_90a -cubin` instead of load_inline (an independent cross-check).
PAIRS.txt has one pair per line: `board demangled kernel name => clean demangled kernel name` (blank lines and `#`
comments ignored); a line without `=>` means the same name on both sides.
Exit status 0 iff every listed pair is text-identical after parameter normalisation.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys

CUOBJDUMP = os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda-13.4"), "bin", "cuobjdump")
PARAM_BASE = 0x210  # first kernel-parameter byte in constant bank 0 on sm_90


def build(name, cu_text, cflags, workdir, include_dirs=()):
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(workdir, "torch_ext"))
    from torch.utils.cpp_extension import load_inline
    # load_inline needs a cpp declaration; the launchers are not called, so declare nothing: functions=[] builds the
    # .cu only. The tag makes the extension name depend on the source (a changed source is rebuilt).
    h = hashlib.sha1((cu_text + " ".join(cflags)).encode())
    for d in include_dirs:  # headers included by the sources are part of the build's identity
        for f in sorted(os.listdir(d)):
            h.update(open(os.path.join(d, f), "rb").read())
    tag = h.hexdigest()[:12]
    # the sources carry their own PYBIND11_MODULE block (as the board file's _build_ext passes them): cpp_sources="", no functions
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0"
    mod = load_inline(name=f"sasscmp_{name}_{tag}", cpp_sources="", cuda_sources=cu_text,
                      extra_cuda_cflags=cflags, extra_cflags=["-O3"], extra_include_paths=list(include_dirs), verbose=False)
    return mod.__file__


def build_nvcc(name, cu_text, cflags, workdir, include_dirs=()):
    """Plain `nvcc -arch=sm_90a -cubin` of the source (torch headers on the include path, as load_inline would): the
    independent cross-check of the load_inline build above. Returns the cubin path."""
    import sysconfig

    from torch.utils import cpp_extension as ce

    h = hashlib.sha1((cu_text + " ".join(cflags)).encode())
    for d in include_dirs:
        for f in sorted(os.listdir(d)):
            h.update(open(os.path.join(d, f), "rb").read())
    base = os.path.join(workdir, f"nvcc_{name}_{h.hexdigest()[:12]}")
    if not os.path.exists(base + ".cubin"):
        open(base + ".cu", "w").write(cu_text)
        cmd = [os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda-13.4"), "bin", "nvcc"), "-cubin", "-gencode=arch=compute_90,code=sm_90", "-O3",
               "-std=c++20", "--expt-relaxed-constexpr", "-lineinfo", "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
               "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__", "-DTORCH_API_INCLUDE_EXTENSION_H",
               "-DTORCH_EXTENSION_NAME=nvcc_cmp", "-D_GLIBCXX_USE_CXX11_ABI=1"]
        for p in ce.include_paths("cuda") + [sysconfig.get_paths()["include"]] + list(include_dirs):
            cmd += ["-I", p]
        cmd += [x for x in cflags if x.startswith("-D")] + ["-x", "cu", base + ".cu", "-o", base + ".cubin"]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    return base + ".cubin"


def dump_sass(so):
    out = subprocess.run([CUOBJDUMP, "-sass", so], capture_output=True, text=True, check=True).stdout
    funcs, cur = {}, None
    ins_re = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;?\s*/\*\s*(0x[0-9a-f]{16})\s*\*/\s*$")
    enc_re = re.compile(r"^\s+/\*\s*(0x[0-9a-f]{16})\s*\*/\s*$")
    for line in out.splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            cur = funcs[m.group(1)] = []
            continue
        if cur is None:
            continue
        m = ins_re.match(line)
        if m:
            cur.append([m.group(2).strip(), m.group(3), None])
            continue
        m = enc_re.match(line)
        if m and cur and cur[-1][2] is None:
            cur[-1][2] = m.group(1)
            continue
        m = re.match(r"^\s*(\.L_x_\d+):", line)
        if m:
            cur.append([m.group(1) + ":", "", ""])
    return funcs


def demangle(names):
    p = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True, check=True)
    return dict(zip(names, p.stdout.splitlines()))


# ---------------------------------------------------------------- Params layout -> field names
_SIZES = {"int": 4, "float": 4, "unsigned": 4, "long long": 8, "unsigned long long": 8, "bool": 1, "int64_t": 8}


def struct_layout(src, ns, sname):
    """[(offset, size, name)] of `struct sname` inside `namespace ns` of the CUDA source text."""
    m = re.search(r"namespace\s+" + re.escape(ns) + r"\s*\{", src)
    if not m:
        return None
    m2 = re.compile(r"struct\s+" + re.escape(sname) + r"\s*\{(.*?)\n\};", re.S).search(src, m.end())
    if not m2:
        return None
    body = re.sub(r"//[^\n]*", "", m2.group(1))
    fields, off = [], 0
    for decl in body.split(";"):
        decl = " ".join(decl.split())
        if not decl:
            continue
        ptr = "*" in decl
        base = decl.split("*")[0] if ptr else decl
        names = [n.strip() for n in (decl.rsplit("*", 1)[1] if ptr else base.split(" ", 1)[1] if " " in base else "").split(",")]
        if ptr:
            size = 8
        else:
            t = base
            t = re.sub(r"^(const|constexpr|unsigned long long|unsigned)\s+", lambda mm: mm.group(0) if mm.group(1).startswith("unsigned") else "", t)
            tname = None
            for k in sorted(_SIZES, key=len, reverse=True):
                if t.startswith(k + " ") or t.startswith(k + "\t"):
                    tname = k
                    break
            if tname is None:
                raise ValueError(f"unknown type in {ns}::{sname}: {decl}")
            size = _SIZES[tname]
            names = [n.strip() for n in t[len(tname):].split(",")]
        for n in names:
            off = (off + size - 1) // size * size
            fields.append((off, size, n))
            off += size
    return fields, (off + 7) // 8 * 8


def normalise(lines, fields, struct_size):
    """Replace c[0x0][0x210 + o] by P(<field>+<delta>) for offsets inside the Params struct."""
    if fields is None:
        return lines
    pat = re.compile(r"c\[0x0\]\[0x([0-9a-f]+)\]")

    def sub(m):
        v = int(m.group(1), 16)
        if v < PARAM_BASE:
            return m.group(0)
        o = v - PARAM_BASE
        if o >= struct_size:
            return f"P(arg+{o - struct_size})"
        for off, size, name in fields:
            if off <= o < off + size:
                return f"P({name}+{o - off})"
        return m.group(0)

    return [[pat.sub(sub, l[0]), l[1], l[2]] for l in lines]


def param_struct_of(demangled):
    m = re.search(r"\((?:[A-Za-z0-9_:]*::)?(\w+::)?(GemmArgs)(?:\)|,)", demangled)
    if not m:
        return None
    ns = re.search(r"([A-Za-z0-9_]+)::(?:GemmArgs)", demangled)
    return (ns.group(1) if ns else None), m.group(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", nargs="+", required=True)
    ap.add_argument("--clean", nargs="+", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--board-include", nargs="*", default=[], help="-I dirs for the board sources")
    ap.add_argument("--clean-include", nargs="*", default=[], help="-I dirs for the clean sources")
    ap.add_argument("--workdir", default="/tmp/sass_compare")
    ap.add_argument("--cflags", default="-O3 -std=c++20 -gencode=arch=compute_90,code=sm_90 --expt-relaxed-constexpr -lineinfo")
    ap.add_argument("--showdiff", type=int, default=12)
    ap.add_argument("--nvcc", action="store_true", help="build with plain `nvcc -gencode=arch=compute_90,code=sm_90 -cubin` instead of load_inline")
    a = ap.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    cflags = a.cflags.split()
    texts = {}
    layout_src = {}   # source text + the headers of the include dirs (the parameter struct may live in a header)
    sides = {}
    for side, files in (("board", a.board), ("clean", a.clean)):
        texts[side] = "\n".join(open(f).read() for f in files)
        layout_src[side] = texts[side] + "".join(open(os.path.join(d, f)).read() for d in (a.board_include if side == "board" else a.clean_include)
                                                 for f in sorted(os.listdir(d)) if f.endswith((".cuh", ".h")))
        so = (build_nvcc if a.nvcc else build)(side, texts[side], cflags, a.workdir,
                                               a.board_include if side == "board" else a.clean_include)
        funcs = dump_sass(so)
        dm = demangle(list(funcs))
        sides[side] = {dm[k]: funcs[k] for k in funcs}
        print(f"[{side}] {len(funcs)} kernels:")
        for k in sorted(sides[side]):
            print(f"    {len(sides[side][k]):6d} lines  {k}")
    pairs = []
    for line in open(a.pairs):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        b, _, c = line.partition("=>")
        pairs.append((b.strip(), (c or b).strip()))
    ok_all = True
    for bn, cn in pairs:
        if bn not in sides["board"] or cn not in sides["clean"]:
            print(f"MISSING  {bn}  =>  {cn}  (board has it: {bn in sides['board']}, clean has it: {cn in sides['clean']})")
            ok_all = False
            continue
        bl, cl = sides["board"][bn], sides["clean"][cn]
        strict = bl == cl
        text = [x[0] for x in bl] == [x[0] for x in cl]
        pb, pc = param_struct_of(bn), param_struct_of(cn)
        nb = normalise(bl, *(struct_layout(layout_src["board"], *pb) or (None, 0))) if pb and pb[0] else bl
        nc = normalise(cl, *(struct_layout(layout_src["clean"], *pc) or (None, 0))) if pc and pc[0] else cl
        norm = [x[0] for x in nb] == [x[0] for x in nc]
        status = "IDENTICAL(strict)" if strict else ("IDENTICAL(text)" if text else ("IDENTICAL(param-normalised)" if norm else "DIFFERENT"))
        print(f"{status:28s} {len(bl):6d}/{len(cl):6d} lines  {bn}  =>  {cn}")
        if not (strict or text or norm):
            ok_all = False
            shown = 0
            for i, (x, y) in enumerate(zip(nb, nc)):
                if x[0] != y[0]:
                    print(f"     line {i}: board: {x[0]}\n              clean: {y[0]}")
                    shown += 1
                    if shown >= a.showdiff:
                        break
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
