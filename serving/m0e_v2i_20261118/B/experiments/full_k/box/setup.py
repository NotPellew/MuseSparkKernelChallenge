"""Build three separate candidate trees and a renamed A control from the immutable judge image."""
import os
from pathlib import Path
import shutil
import subprocess

import spec

v28 = spec.REPO / "serving/m0e_20261116_v28/manifest"
roots = Path(os.environ["B_WORK"]) / "trees"
roots.mkdir()
stock = roots / "stock"
(stock / "python").mkdir(parents=True)
# The image has the platform-specific .so files and _version.py. Its tracked
# Python sources are byte identical to 297e54fd; retain the image-only binaries.
shutil.copytree("/sgl-workspace/sglang/python/sglang", stock / "python/sglang", symlinks=True)
# The image flattened the source tree's symlinks. Recreate their canonical targets.
for row in (v28 / "297e54fd_symlinks.tsv").read_text().splitlines():
    name, target = row.split("\t")
    path = stock / name
    if path.is_symlink() and path.readlink() == Path(target):
        continue
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)
    path.symlink_to(target)
subprocess.run(["md5sum", "-c", "--quiet", str(v28 / "base_297e54fd.md5")], cwd=stock, check=True)
for arm in ("A", "C", "B"):
    target = roots / arm
    shutil.copytree(stock, target, symlinks=True)
    patch = spec.patch_for(arm)
    for check in (["--check"], []):
        subprocess.run(["git", "apply", "--whitespace=error-all", *check, str(patch)], cwd=target, check=True)
    row = {"files": spec.installed_hashes(target, arm), "patch": spec.md5(patch.read_bytes()).hexdigest()}
    spec.check_identity(row, arm)
    print("[tree]", arm, row["patch"])

