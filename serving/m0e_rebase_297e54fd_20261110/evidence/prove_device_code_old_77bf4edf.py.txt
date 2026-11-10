#!/usr/bin/env python3
"""Prove that M0e compiles exactly what M0d compiles (CPU only; no compiler or GPU is run).

  .venv/bin/python -I -B serving/m0e_rebase_297e54fd_20261110/tests/prove_device_code.py --tree <M0e tree from make_tree.sh>

Checks, for every define state M0d builds by default:
  1. the assembled CUDA and C++ texts equal M0d's CUDA_SRC / CPP_SRC byte for byte (and Sol's SHA256);
  2. the (main, small) define tuples are equal for every scale family (LUT, PRMT, PRMT + SC6);
  3. every keyword torch's load_inline receives (name, both sources, functions, CUDA flags, verbose) is equal,
     with the device capability faked as (9, 0), the only one admitted; equal names mean equal
     TORCH_EXTENSION_NAME and build directory, so -lineinfo paths are equal too;
  4. the build child's source text and the PDL setting are equal.
Writes tests/out/device_code_proof.json and exits 1 on any difference.
"""
import argparse
import hashlib
import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
M0D_PATCH = REPO / "serving/release_m0d_20261104/patch.diff"
M0D_PATCH_MD5 = "d3dc7926f67935872d8a0234ffd25c6b"
M0D_CUDA_SHA256 = "2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527"
NEW_FILE = "python/sglang/srt/layers/moe/muse_spark_fast_moe.py"


def m0d_module_text(patch: str) -> str:
    """The new file of the frozen M0d patch, from its unified diff."""
    start = patch.index(f"+++ b/{NEW_FILE}\n")
    body = patch[start:].split("\n")[2:]  # skip the +++ line and the @@ header
    out = []
    for line in body:
        if line.startswith("diff --git"):
            break
        if line.startswith("+"):
            out.append(line[1:])
    return "\n".join(out) + "\n"


def load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeExt:
    def __init__(self, name):
        self.__name__ = name
        self.pdl = None

    def okc_set_pdl(self, on):
        self.pdl = on


def capture(fn, defines):
    seen = {}

    def fake_load_inline(**kw):
        seen.update(kw)
        return _FakeExt(kw["name"])

    return fake_load_inline, seen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--out", default=str(HERE / "out/device_code_proof.json"))
    a = ap.parse_args()
    pkg = Path(a.tree) / "python/sglang/srt/layers/moe/muse_spark_wgs"
    patch = M0D_PATCH.read_bytes()
    rec = {"m0d_patch_md5": hashlib.md5(patch).hexdigest(), "checks": {}}
    ok = rec["m0d_patch_md5"] == M0D_PATCH_MD5
    text = m0d_module_text(patch.decode())
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m0d_module.py"
        p.write_text(text)
        rec["m0d_module_md5"] = hashlib.md5(text.encode()).hexdigest()
        torch.cuda.get_device_capability = lambda *args: (9, 0)
        m0d = load_by_path("m0d_frozen", p)
    m0e = load_by_path("m0e_build", pkg / "build.py")

    cuda, cpp = m0e.cuda_source(), m0e.cpp_source()
    rec["checks"]["cuda_text_equal"] = cuda == m0d.CUDA_SRC
    rec["checks"]["cuda_sha256_matches_sol"] = hashlib.sha256(cuda.encode()).hexdigest() == M0D_CUDA_SHA256
    rec["checks"]["cpp_text_equal"] = cpp == m0d.CPP_SRC
    rec["cuda_sha256"] = hashlib.sha256(cuda.encode()).hexdigest()
    rec["cpp_sha256"] = hashlib.sha256(cpp.encode()).hexdigest()
    rec["cuda_bytes"], rec["cuda_lines"] = len(cuda.encode()), len(cuda.splitlines())

    # M0d's Arm A defaults, read from its environ hunk: main EAGER_DONE_A=True, small EAGER_DONE_A_SMALL_T=False.
    env = dict(re.findall(r"\+\s+(SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A\w*) = EnvBool\((True|False)\)", patch.decode()))
    rec["m0d_env_defaults"] = env
    main_on, small_on = env["SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A"] == "True", env["SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A_SMALL_T"] == "True"
    families = {"lut": (False, False), "prmt": (True, False), "prmt_sc6": (True, True)}
    rec["builds"] = {}
    for fam, (prmt, sc6) in families.items():
        old = (m0d._module_defines(prmt=prmt, sc6=sc6, eager_done_a=main_on),
               m0d._module_defines(prmt=prmt, sc6=sc6, eager_done_a=small_on))
        new = m0e.kernel_defines(prmt=prmt, sc6=sc6)
        entry = {"defines_equal": old == new, "builds": []}
        for which, d_old, d_new in zip(("main", "small"), old, new):
            f_old, seen_old = capture(None, d_old)
            f_new, seen_new = capture(None, d_new)
            m0d.load_inline = f_old
            m0d._EXTS.clear()
            ext_old = m0d._ext(d_old)
            torch.utils.cpp_extension.load_inline = f_new
            m0e._EXTS.clear()
            ext_new = m0e._ext(d_new)
            same = {k: seen_old.get(k) == seen_new.get(k) for k in sorted(set(seen_old) | set(seen_new))}
            entry["builds"].append({"which": which, "defines": list(d_new), "name": seen_new["name"],
                                    "load_inline_kwargs_equal": same, "pdl_equal": ext_old.pdl == ext_new.pdl == 0,
                                    "cflags": seen_new["extra_cuda_cflags"]})
            ok &= all(same.values()) and ext_old.pdl == ext_new.pdl
        ok &= entry["defines_equal"]
        rec["builds"][fam] = entry
    rec["checks"]["child_source_equal"] = m0d._CHILD_SRC == m0e._CHILD_SRC
    ok &= all(rec["checks"].values())
    rec["verdict"] = "IDENTICAL" if ok else "DIFFERENT"
    out = Path(a.out)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"verdict": rec["verdict"], "checks": rec["checks"], "cuda_sha256": rec["cuda_sha256"],
                      "builds": {f: [b["name"] for b in e["builds"]] for f, e in rec["builds"].items()}}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
