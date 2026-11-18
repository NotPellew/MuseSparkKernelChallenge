"""Seal the small, explicit delta to A and the full patch's resulting file digests."""
import argparse
import os
import subprocess
import hashlib
import json
from pathlib import Path
import re

TESTS = Path(__file__).resolve().parent
B = TESTS.parent
A = B.parent
REPO = A.parents[1]
PKG = "python/sglang/srt/layers/moe/muse_spark_wgs"
LAYER = "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py"
A_MD5 = "fcaab758fcb8a0f8a6a2bd56aabc2bee"
PINFILE = B / "evidence/stage_pins.json"


def digest(data, algorithm="md5"):
    return hashlib.new(algorithm, data).hexdigest()


def patch_parts(path):
    pieces = re.split(rb"(?=^diff --git )", path.read_bytes(), flags=re.M)
    return {p.splitlines()[0].split(b" b/")[1].decode(): p for p in pieces if p}


def added_source(part):
    assert b"--- /dev/null\n" in part
    return b"".join(line[1:] for line in part.splitlines(keepends=True)
                    if line.startswith(b"+") and not line.startswith(b"+++ "))


def source_inventory():
    assert digest((A / "patch.diff").read_bytes()) == A_MD5
    parent = A / "B"
    assert digest((parent / "patch.diff").read_bytes()) == "8f97133774f5acf97cd6e2a034392291"
    a, b = patch_parts(parent / "patch.diff"), patch_parts(B / "patch.diff")
    assert all(b.get(name) == data for name, data in a.items())
    extra = set(b) - set(a)
    assert extra == {
        "python/sglang/srt/distributed/device_communicators/shm_broadcast.py",
        "python/sglang/srt/distributed/parallel_state.py",
        "python/sglang/srt/managers/scheduler_components/request_receiver.py",
        "python/sglang/srt/utils/common.py",
        "python/sglang/srt/speculative/dflash_info_v2.py",
        "python/sglang/srt/speculative/dflash_utils.py",
    }, extra
    tree = {path: h for h, path in (line.split("  ", 1)
            for line in (parent / "evidence/tree.md5").read_text().splitlines())}
    base = Path(os.environ["DEV_JOB_SCRATCH"]) / "base"
    for name in sorted(extra):
        result = subprocess.run(["patch", "--silent", "--fuzz=0", "-o", "-", str(base/name)],
                                input=b[name], capture_output=True, check=True)
        tree[name] = digest(result.stdout)
    return tree, b


def seal():
    tree, b = source_inventory()
    def compiled_part(name):
        data = added_source(b[f"{PKG}/csrc/{name}"])
        marker = b"// clang-format off\n"
        assert data.count(marker) == 1
        return data.split(marker)[1]
    cu = b"".join(compiled_part(n) for n in ["wgs_common.cuh", "wgs_pipeline.cuh",
                  "wgs_kernel.cuh", "wgs_launch.cu", "wgs_grouped.cu"])
    return {"md5": digest((B / "patch.diff").read_bytes()), "tree": tree,
            "cuda_sha256": digest(cu, "sha256"), "cuda_tag": digest(cu, "sha1")[:8],
            "cpp_sha256": digest(compiled_part("wgs_api.h"), "sha256")}


def load():
    frozen = json.loads(PINFILE.read_text())
    assert frozen == seal(), "candidate has changed since the stage pins were recorded"
    return frozen


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    if args.seal:
        data = seal()
        PINFILE.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        print("B_STAGE_PINS", data["md5"], len(data["tree"]))
    else:
        print("B_STAGE_PINS_OK", load()["md5"])
