"""Pin E plus D’s six independent files and the revised Muse model."""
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
    model = "python/sglang/srt/models/muse_spark.py"
    parent = A / "F/patch.diff"
    assert digest(parent.read_bytes()) == "da69eb74347d68773f354312f32554bb"
    base, f = map(patch_parts, (parent, B / "patch.diff"))
    assert f.keys() == base.keys()
    assert {k for k in f if f[k] != base[k]} == {model}
    pinned = json.loads((A / "F/evidence/stage_pins.json").read_text())
    assert pinned["md5"] == digest(parent.read_bytes())
    tree = dict(pinned["tree"])
    source = Path(os.environ["DEV_JOB_SCRATCH"]) / "base" / model
    result = subprocess.run(["patch", "--batch", "--silent", "--fuzz=0", "-o", "-", str(source)],
                            input=f[model], capture_output=True, check=True)
    tree[model] = digest(result.stdout)
    return tree, f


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
        print("G_STAGE_PINS", data["md5"], len(data["tree"]))
    else:
        print("G_STAGE_PINS_OK", load()["md5"])
