"""Exercise the three B extension builder paths and compare them to the sealed compiler inputs."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.utils.cpp_extension

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pins import PKG, digest, load


def test(tree, pins):
    pkg = tree / PKG
    want = pins["tree"]
    checks = {
        "runner_unchanged_but_the_regrouped_path": digest((pkg / "runner.py").read_bytes()) == want[PKG + "/runner.py"],
        "packing_unchanged_but_the_bank_allocation": digest((pkg / "packing.py").read_bytes()) == want[PKG + "/packing.py"],
        "csrc_files_pinned": all((tree / p).exists() and digest((tree / p).read_bytes()) == h
                                 for p, h in want.items() if "/csrc/" in p),
    }
    spec = importlib.util.spec_from_file_location("candidate_build", pkg / "build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    cu, cpp = build.cuda_source(), build.cpp_source()
    checks["cuda_sha256_pinned"] = digest(cu.encode(), "sha256") == pins["cuda_sha256"]
    checks["cpp_sha256_pinned"] = digest(cpp.encode(), "sha256") == pins["cpp_sha256"]
    seen = {}
    for family, scales, flags in [
        ("LUT", (False, False), []),
        ("PRMT", (True, False), ["-DWGS_PRMT_SCALES=1"]),
        ("SC6", (True, True), ["-DWGS_PRMT_SCALES=1", "-DWGS_SC6_SCALES=1"]),
    ]:
        defs = build.kernel_defines(prmt=scales[0], sc6=scales[1])
        suffix = "_".join(a[2:].replace("=", "").lower() for a in flags) or "main"
        name = f"sgl_muse_wgs_moe_{pins['cuda_tag']}_{suffix}_sm90a"
        with patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)), patch.object(
            torch.utils.cpp_extension, "load_inline", return_value=SimpleNamespace(__name__=name)
        ) as loader:
            first = build._ext(defs)
            assert build._ext(defs) is first
            loader.assert_called_once()
            kw = loader.call_args.kwargs
            expected = dict(name=name, cpp_sources=cpp, cuda_sources=cu, functions=["wgs_moe_forward", "wgs_grouped_forward"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", *flags],
                            verbose=False)
            checks[family + "_compiler_kwargs"] = kw == expected and list(defs) == flags
            seen[family] = {k: v for k, v in kw.items() if k not in ("cpp_sources", "cuda_sources")}
    return checks, seen


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--ref-tree", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        checks, seen = test(args.tree, load())
        result = {"verdict": "PINNED" if all(checks.values()) else "DIFFERENT",
                  "checks": checks, "actual_build_kwargs": seen}
    except (OSError, AttributeError, AssertionError, TypeError, ValueError, RuntimeError) as exc:
        result = {"verdict": "DIFFERENT", "error": str(exc)}
    text = json.dumps(result, indent=1)
    args.out.write_text(text + "\n")
    print(text)
    sys.exit(0 if result["verdict"] == "PINNED" else 1)
