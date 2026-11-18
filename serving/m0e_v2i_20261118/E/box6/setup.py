"""Check the stock tree, apply exactly one frozen patch and add common diagnostics."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from instrument import annotate

box = Path(__file__).resolve().parent
PATCHES = {"B": "8f97133774f5acf97cd6e2a034392291", "E": "01647ff42c954b2d7920e55e8841f314"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def fingerprint(tree, names):
    return {name: hashlib.sha256((tree/name).read_bytes()).hexdigest() if (tree/name).is_file() else None for name in names}


def setup(tree, arms, arm):
    original = json.loads((box/"original.json").read_bytes())
    require(fingerprint(tree, original) == original, "wrong base or dirty image")
    require(arm in ("stock", "B", "E"), "unknown arm")
    if arm != "stock":
        patch = arms / arm / "patch.diff"
        require(hashlib.md5(patch.read_bytes()).hexdigest() == PATCHES[arm], "wrong patch")
        subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(patch.resolve())], cwd=tree, check=True)
        for line in (arms/arm/"evidence/tree.md5").read_text().splitlines():
            digest, name = line.split("  ", 1)
            require(hashlib.md5((tree/name).read_bytes()).hexdigest() == digest, name)
    annotate(tree, arm)
    return fingerprint(tree, original)


if __name__ == "__main__":
    arm = sys.argv[1]
    manifest = setup(Path("/sgl-workspace/sglang"), Path("/arms"), arm)
    require(manifest == json.loads((box/"installed.json").read_bytes())[arm], "instrumented source fingerprint")
    Path("/out/sources.json").write_text(json.dumps(manifest, indent=2))

