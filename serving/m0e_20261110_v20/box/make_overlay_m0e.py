#!/usr/bin/env python3
"""The tree stage 2b's patched arm runs: the IMAGE's installed SGLang package with the M0e patch applied (STAGES.md stage 2b;
the method of serving/rehearsal_2026-10-30/make_overlay.py, whose own import check names the old port module). Run inside
the judge-image container; standard library only:

  python3 -I make_overlay_m0e.py --patch PATCH --out DIR --expect-tree TREE/python --record overlay.json
  -> PYTHONPATH=DIR/python                     (prints OVERLAY_OK DIR)

DIR/python/sglang is a copy of the image's installed package (its bundled .so files and _version.py included) with the
patch applied by `git apply --whitespace=error-all`; every other entry of the image's repo root and python/ dir is a symlink,
so every parents[N] lookup resolves as in the image. Refuses (exit 1, nothing at DIR) unless: the image package has its
bundled Rust TreeCore .so; the patch applies; every file of --expect-tree (= the launcher's 297e54fd base + the patch) is
byte-identical in the overlay and the overlay adds only .so / _version.py; in a fresh interpreter with only PYTHONPATH set,
`sglang` resolves under DIR, the TreeCore bindings import and sglang.srt.layers.moe.muse_spark_wgs.admission imports.
The record has both package roots, the patch md5 and the md5 of every bundled .so in the image and in the overlay.
"""
from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import os
import shutil
import subprocess
import sys

TREECORE = "srt/mem_cache/rust_tree_core"
EXTRA_OK = (".so",)
EXTRA_NAMES = ("_version.py",)


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def image_pkg(python: str) -> str:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([python, "-c", "import os, sglang; print(os.path.dirname(os.path.realpath(sglang.__file__)))"],
                         env=env, cwd="/", capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise SystemExit(f"cannot locate the installed sglang: {out.stderr.strip()[-300:]}")
    return out.stdout.strip()


def so_files(pkg: str) -> dict:
    out = {}
    for base, dirs, files in os.walk(pkg):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            if f.endswith(".so"):
                p = os.path.join(base, f)
                out[os.path.relpath(p, pkg)] = md5(p)
    return out


def compare_tree(pkg: str, expect: str) -> list:
    """Every file under expect/sglang exists identically in pkg; pkg may only add binaries and _version.py."""
    errs = []
    for base, dirs, files in os.walk(os.path.join(expect, "sglang")):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            if f.endswith(".pyc"):
                continue
            want = os.path.join(base, f)
            rel = os.path.relpath(want, expect)
            have = os.path.join(os.path.dirname(pkg), rel)
            if not os.path.isfile(have):
                errs.append(f"missing in overlay: {rel}")
            elif not filecmp.cmp(want, have, shallow=False):
                errs.append(f"differs from the reviewed tree: {rel}")
    for base, dirs, files in os.walk(pkg):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            rel = os.path.relpath(os.path.join(base, f), os.path.dirname(pkg))
            if f.endswith(".pyc") or f.endswith(EXTRA_OK) or f in EXTRA_NAMES:
                continue
            if not os.path.isfile(os.path.join(expect, rel)):
                errs.append(f"extra file in overlay: {rel}")
    return errs


def import_check(python: str, pydir: str) -> str:
    code = ("import os, sglang\n"
            "assert os.path.realpath(sglang.__file__).startswith(os.path.realpath(os.environ['PYTHONPATH'])), sglang.__file__\n"
            "from sglang.srt.mem_cache.rust_tree_core.extension import bindings\n"
            "import sglang.srt.layers.moe.muse_spark_wgs.admission as adm\n"
            "import sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe as q\n"   # v17: 297e54fd moved it into layers/muse_spark/
            "print('IMPORTS_OK', os.path.realpath(sglang.__file__), os.path.realpath(bindings.__file__), os.path.realpath(adm.__file__),"
            " hasattr(q, '_fast_moe_may_run'))\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = pydir
    out = subprocess.run([python, "-c", code], env=env, cwd="/", capture_output=True, text=True, timeout=300)
    if out.returncode != 0:
        raise RuntimeError(f"import check failed: {(out.stdout + out.stderr).strip()[-600:]}")
    return out.stdout.strip().splitlines()[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-tree", required=True)
    ap.add_argument("--record", required=True)
    ap.add_argument("--python", default="python3")
    a = ap.parse_args()
    rec = {"patch": a.patch, "patch_md5": md5(a.patch), "ok": False}
    try:
        pkg_src = image_pkg(a.python)
        src = os.path.dirname(os.path.dirname(pkg_src))  # the image's repo root (<root>/python/sglang)
        rec.update(image_pkg=pkg_src, image_root=src)
        if os.path.basename(pkg_src) != "sglang" or os.path.basename(os.path.dirname(pkg_src)) != "python":
            raise RuntimeError(f"the installed package {pkg_src} is not <repo>/python/sglang")
        so = [f for f in os.listdir(os.path.join(pkg_src, TREECORE)) if f.endswith(".so")]
        if not so:
            raise RuntimeError(f"{pkg_src} has no bundled Rust TreeCore .so; this is not the image's built install")
        tmp = a.out.rstrip("/") + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(os.path.join(tmp, "python"))
        for e in os.listdir(src):
            if e != "python":
                os.symlink(os.path.join(src, e), os.path.join(tmp, e))
        for e in os.listdir(os.path.join(src, "python")):
            if e != "sglang":
                os.symlink(os.path.join(src, "python", e), os.path.join(tmp, "python", e))
        shutil.copytree(pkg_src, os.path.join(tmp, "python", "sglang"), symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for args in (["--check"], []):
            r = subprocess.run(["git", "apply", "--whitespace=error-all", *args, os.path.abspath(a.patch)], cwd=tmp,
                               capture_output=True, text=True, timeout=120)
            if r.returncode != 0:
                raise RuntimeError(f"git apply {' '.join(args)} failed: {r.stderr.strip()[-400:]}")
        errs = compare_tree(os.path.join(tmp, "python", "sglang"), a.expect_tree)
        rec["compare_errors"] = errs[:50]
        rec["compare_error_count"] = len(errs)
        if errs:
            raise RuntimeError(f"overlay != reviewed tree: {len(errs)} differences, first: {errs[0]}")
        shutil.rmtree(a.out, ignore_errors=True)
        os.rename(tmp, a.out)
        line = import_check(a.python, os.path.join(a.out, "python"))
        rec.update(overlay_pkg=os.path.realpath(os.path.join(a.out, "python", "sglang")), import_line=line,
                   so_image=so_files(pkg_src), so_overlay=so_files(os.path.join(a.out, "python", "sglang")), ok=True)
    except Exception as exc:  # noqa: BLE001 - recorded; nothing is left at --out
        rec["error"] = f"{type(exc).__name__}: {exc}"
        shutil.rmtree(a.out, ignore_errors=True)
        shutil.rmtree(a.out.rstrip("/") + ".tmp", ignore_errors=True)
    with open(a.record, "w") as fh:
        json.dump(rec, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"OVERLAY_OK {a.out}" if rec["ok"] else f"OVERLAY_REFUSED {rec.get('error')}")
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
