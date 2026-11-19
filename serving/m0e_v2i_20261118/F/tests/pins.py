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
    baseline = A / "B/patch.diff"
    scheduler = A / "D/patch.diff"
    parent = A / "E/patch.diff"
    for path, expected in (
        (baseline, "8f97133774f5acf97cd6e2a034392291"),
        (scheduler, "10c0c08371b7ccd1962d38ffc9cd221b"),
        (parent, "01647ff42c954b2d7920e55e8841f314"),
    ):
        assert digest(path.read_bytes()) == expected, path
    b, d, e, f = map(patch_parts, (baseline, scheduler, parent, B / "patch.diff"))
    extra = d.keys() - b.keys()
    assert len(extra) == 6 and extra.isdisjoint(e)
    assert all(d[name] == data for name, data in b.items())
    assert f.keys() == e.keys() | extra
    assert {key for key in e if f[key] != e[key]} == {model}
    assert all(f[key] == d[key] for key in extra)
    tree = {}
    for path in ("E", "D"):
        pinned = json.loads((A / path / "evidence/stage_pins.json").read_text())
        assert pinned["md5"] == digest((A / path / "patch.diff").read_bytes())
        for key in (e.keys() if path == "E" else extra):
            tree[key] = pinned["tree"][key]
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
        print("F_STAGE_PINS", data["md5"], len(data["tree"]))
    else:
        print("F_STAGE_PINS_OK", load()["md5"])
