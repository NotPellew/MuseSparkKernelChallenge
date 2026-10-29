#!/usr/bin/env python3
"""Decode port of the MoE holes FFPI (WGS final: pass 1 parks each local route's y slice in the idle ring smem, pass 2
reads it back instead of re-reading the rows from L2; in place, bit-identical output). WGS moe_fused build only, so it
touches decode's T >= 32 shapes (d32, v16, v32); TINY / TINY2 / MID compile none of it. No runtime or prepare-time switch:
OKC_FFP is a compile-time define, default 1 in the ported text (gate-both-states rule: nothing to switch).

The hunks are make_ffp.py's (problems/moe_w4a16/holes, the standalone candidate cand_ffpi.py b13c6952), not a copy of it.
Takes any decode base whose WGS final is c1b's text (v2bw4 and stack8b are) and writes a patched copy; the base is not edited.
Fails closed: every anchor must occur exactly once, the fence counts must not move, and it refuses to apply twice.

  python3 problems/decode_layer/ffpi_port/make_ffpiport.py problems/decode_layer/stack/cand_stack8b.py \\
      -o problems/decode_layer/ffpi_port/cand_stack8b_ffpi.py
"""
import argparse
import hashlib
import importlib.util
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MAKE_FFP = os.path.join(REPO, "problems", "moe_w4a16", "holes", "make_ffp.py")
ONE_MB = 1_000_000
FENCE_KEYS = ("NP_READ_PROXY_FENCE", "NP_WAR_FENCE(", "NP_GLOBAL_PROXY_FENCE(", "fence.proxy.async")
NAME_RE = re.compile(r'name=f"([A-Za-z0-9_]*okc_moe_w4a16[A-Za-z0-9_]*)_\{tag\}_sm\{arch\}"')
DEFINE_ANCHOR = "#ifndef OKC_WGSFINSS\n"
DEFINE_NEW = ("#ifndef OKC_FFP\n#define OKC_FFP 1  // ffpi_port: WGS final pass-2 reads pass 1's y from the idle ring smem\n"
              "#endif\n#ifndef OKC_WGSFINSS\n")


def load_make_ffp():
    spec = importlib.util.spec_from_file_location("make_ffp", MAKE_FFP)
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    return mf


def rep1(t, old, new, what):
    n = t.count(old)
    if n != 1:
        raise SystemExit(f"{what}: anchor count {n}, want 1")
    return t.replace(old, new)


def main():
    ap = argparse.ArgumentParser(description="Emit a decode file with the FFPI WGS final (WGS moe_fused build only).")
    ap.add_argument("base")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()
    base_path, out_path = os.path.abspath(args.base), os.path.abspath(args.output)
    if base_path == out_path:
        raise SystemExit("output path is the base path")
    raw = open(base_path, encoding="utf-8").read()
    base_md5 = hashlib.md5(raw.encode()).hexdigest()
    if "OKC_FFP" in raw or "_ffpi_" in raw:
        raise SystemExit("base already carries OKC_FFP / an _ffpi_ module name; refusing to apply twice")
    mf = load_make_ffp()
    t = raw
    t = rep1(t, DEFINE_ANCHOR, DEFINE_NEW, "OKC_WGSFINSS define")
    t = rep1(t, mf.INL_HEAD_OLD, mf.INL_HEAD_NEW, "WGS final head")
    t = rep1(t, mf.INL_P1_OLD, mf.INL_P1_NEW, "WGS final pass 1")
    t = rep1(t, mf.INL_P2_OLD, mf.INL_P2_NEW, "WGS final pass 2")
    names = NAME_RE.findall(t)
    if len(names) != 1:
        raise SystemExit(f"moe load_inline name: {len(names)} matches, want 1 ({names})")
    old = f'name=f"{names[0]}_{{tag}}_sm{{arch}}"'
    t = rep1(t, old, f'name=f"{names[0]}_ffpi_{{tag}}_sm{{arch}}"', "moe module name")
    before = {k: raw.count(k) for k in FENCE_KEYS}
    after = {k: t.count(k) for k in FENCE_KEYS}
    if before != after:
        raise SystemExit(f"fence counts moved: {before} -> {after}")
    first, rest = t.split("\n", 1)
    if first != "# okc: problem=muse_decode_layer":
        raise SystemExit(f"first line is not a decode okc header: {first!r}")
    t = (first + "\n" + f"# ffpi_port problems/decode_layer/ffpi_port/make_ffpiport.py base={os.path.relpath(base_path, REPO)} "
         f"md5={base_md5} (WGS final pass 2 from smem; make_ffp.py hunks)\n" + rest)
    if len(t.encode()) >= ONE_MB:
        raise SystemExit(f"output is {len(t.encode())} bytes (>= 1 MB submission limit)")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    open(out_path, "w", encoding="utf-8").write(t)
    print(f"{os.path.relpath(out_path, REPO)} md5 {hashlib.md5(t.encode()).hexdigest()} bytes {len(t.encode())} "
          f"(base {base_md5[:8]}, module {names[0]}_ffpi_)")


if __name__ == "__main__":
    main()
