#!/usr/bin/env python3
"""Build the tree the rehearsal's "our tree" arms run: the IMAGE's installed SGLang with OUR PATCH applied.

  python3 serving/rehearsal_2026-10-30/make_overlay.py --patch serving/rehearsal_2026-10-30/out/patch_c1b.diff \
      --out /okc_cache/rh/overlay/<patch md5 8> [--expect-tree serving/sglang/python]
  -> PYTHONPATH=<out>/python    (prints OVERLAY_OK <out>)

Why: serving/sglang is a source-only checkout. SGLang's Rust extensions (rust_tree_core.mem_cache and three more) are
built when the image is built and live inside the image's package dir; the image sets SGLANG_RUST_BUILD_MODE=never,
so the source tree dies at startup ("... is not bundled or cached", box job 0671). The overlay is
  <out>/python/sglang       a copy of the image's installed package (bundled .so files and _version.py included)
                            with patch_c1b.diff applied by `git apply` (the actual submission artifact)
  <out>/python/<other>      symlinks to the image's python/ entries
  <out>/<other>             symlinks to the image's repo root entries (rust/, ...), so every parents[N] lookup in the
                            package resolves exactly as it does in the image
Checks before OVERLAY_OK (any failure: exit 1, nothing left at <out>): the image package has the bundled TreeCore
.so; the patch applies cleanly; every .py file of the overlay package is byte-identical to --expect-tree (= our
reviewed tree) and the only extra files are binaries / _version.py; in a fresh interpreter `import sglang` resolves to
the overlay and the Rust TreeCore bindings + the port module import.
"""
from __future__ import annotations

import argparse
import filecmp
import hashlib
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TREECORE = "sglang/srt/mem_cache/rust_tree_core"
EXTRA_OK = (".so",)  # binaries the image built; our tree has none
EXTRA_NAMES = ("_version.py",)  # setuptools-scm output of the image build


def image_root(python: str) -> str:
    """Repo root of the SGLang the interpreter imports without PYTHONPATH (the image's install)."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([python, "-c", "import sglang, os; print(os.path.dirname(os.path.dirname(os.path.dirname("
                          "os.path.abspath(sglang.__file__)))))"], env=env, cwd="/", capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"cannot locate the installed sglang: {out.stderr.strip()[-300:]}")
    return out.stdout.strip()


def md5(path: str) -> str:
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def compare_tree(pkg: str, expect: str) -> list:
    """Every file under expect/sglang must exist identically in pkg; pkg may only add binaries and _version.py."""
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
            "from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore\n"
            "import sglang.srt.layers.moe.muse_spark_fast_moe as f\n"
            "from sglang.srt.environ import envs\n"
            "print('IMPORTS_OK', sglang.__file__, bindings.__file__, f.DEFAULT_LAYOUT, envs.SGLANG_RUST_BUILD_MODE.get())\n")
    env = dict(os.environ, PYTHONPATH=pydir)
    out = subprocess.run([python, "-c", code], env=env, cwd="/", capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"import check failed: {(out.stdout + out.stderr).strip()[-600:]}")
    return out.stdout.strip().splitlines()[-1]


def build(patch: str, out: str, expect: str, src: str, python: str) -> str:
    pkg_src = os.path.join(src, "python", "sglang")
    so = [f for f in os.listdir(os.path.join(pkg_src, "srt/mem_cache/rust_tree_core")) if f.endswith(".so")]
    if not so:
        raise RuntimeError(f"{pkg_src} has no bundled Rust TreeCore .so; this is not the image's built install")
    tmp = out.rstrip("/") + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "python"))
    try:
        for e in os.listdir(src):
            if e != "python":
                os.symlink(os.path.join(src, e), os.path.join(tmp, e))
        for e in os.listdir(os.path.join(src, "python")):
            if e != "sglang":
                os.symlink(os.path.join(src, "python", e), os.path.join(tmp, "python", e))
        shutil.copytree(pkg_src, os.path.join(tmp, "python", "sglang"), symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for args in (["--check"], []):
            r = subprocess.run(["git", "apply", *args, os.path.abspath(patch)], cwd=tmp, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"git apply {' '.join(args)} failed: {r.stderr.strip()[-400:]}")
        errs = compare_tree(os.path.join(tmp, "python", "sglang"), expect)
        if errs:
            raise RuntimeError("overlay != reviewed tree: " + "; ".join(errs[:6]) + (f" (+{len(errs) - 6})" if len(errs) > 6 else ""))
        line = import_check(python, os.path.join(tmp, "python"))
        with open(os.path.join(tmp, "OK"), "w") as fh:
            fh.write(f"patch {md5(patch)}\nimage {src}\nbundled {' '.join(sorted(so))}\n{line}\n")
        shutil.rmtree(out, ignore_errors=True)
        os.rename(tmp, out)
        return line
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-tree", default=os.path.join(ROOT, "serving/sglang/python"))
    ap.add_argument("--image-root", default=None, help="default: the repo root of the sglang importable without PYTHONPATH")
    a = ap.parse_args(argv)
    src = a.image_root or image_root(sys.executable)
    if os.path.isfile(os.path.join(a.out, "OK")) and f"patch {md5(a.patch)}" in open(os.path.join(a.out, "OK")).read():
        errs = compare_tree(os.path.join(a.out, "python", "sglang"), a.expect_tree)
        if not errs:
            print(f"OVERLAY_OK {a.out} (reused) {import_check(sys.executable, os.path.join(a.out, 'python'))}")
            return 0
    try:
        line = build(a.patch, a.out, a.expect_tree, src, sys.executable)
    except Exception as exc:  # noqa: BLE001
        print(f"OVERLAY_FAIL {type(exc).__name__}: {exc}")
        return 1
    print(f"OVERLAY_OK {a.out} {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
