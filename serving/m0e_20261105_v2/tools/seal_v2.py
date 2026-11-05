#!/usr/bin/env python3
"""Seal the M0e v2 packet (stdlib only), from the repo root:

  python3 -I serving/m0e_20261105_v2/tools/seal_v2.py --tree DIR      (DIR from tests/make_tree.sh on this patch)

1. box/m0e_score.py: EXPECTED_PATCH_MD5 := md5(patch.diff) (refuses if it already holds another md5);
2. manifest/tree_m0e.md5: md5 of every file the patch touches, read from DIR (refuses if one is missing);
3. PINS_m0e.md5: every launcher input (repo-relative), the reused pinned files with their sealed md5 asserted;
4. MD5SUMS_m0e: every file here except REPORT.md, MD5SUMS_m0e and tests/out/ (no __pycache__ may exist);
then verifies all of them and that the v1 packet still matches its own seals. Prints the three seal md5s.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]
REPO = V2.parents[1]
REL = V2.relative_to(REPO)
REUSED = {"serving/m0_20261104_realprobe/box/realprobe.py": "29f0846e1981e24db25d4bfebb650044",
          "serving/m0_20261104_realprobe/box/rp_lib.sh": "229f9acb3c148d20e43a1de9ca89ea99",
          "serving/m0_20261104_realprobe/box/hfrange.py": "d6706adb16f4887b787fdba8154285ee",
          "serving/m0_20261104_realprobe/manifest/PINNED_MANIFEST.json": "657f5e2600cbbe3b0e8a7415843cbb17",
          "serving/m0_20261104_realprobe/manifest/tensor_map.json": "b1cd25ebb82868d3bd67919d941a0e88",
          "serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5": "bfbed17ce1f660494cc807be8ff92017",
          "serving/m0_20261104_realprobe/manifest/official/config.json": "961e27a14f54d7b350f56d8f9fec5512",
          "serving/m0_20261104_realprobe/manifest/official/hf_quant_config.json": "dd082323bf378986a402243f3e3e96a0",
          "serving/m0_20261104_gate/box/gate_lib.py": "610a74c0301c2bfc4a8379bdb484892e"}
OWN = ["PREREG_m0e.md", "patch.diff", "box/run_m0e.sh", "box/detached.sh", "box/m0e_probe.py", "box/m0e_score.py",
       "box/operator/session.py", "box/operator/stop_plan.py", "tools/finalize_bounds.py", "manifest/items.json",
       "manifest/fetch_plan.json", "manifest/tree_m0e.md5"]


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    tree = Path(ap.parse_args().tree)
    patch = V2 / "patch.diff"
    pm = md5(patch)
    score = V2 / "box/m0e_score.py"
    s = score.read_text()
    m = re.search(r'^EXPECTED_PATCH_MD5 = "([^"]*)"', s, re.M)
    if not m or m.group(1) not in ("__PATCH_MD5__", pm):
        raise SystemExit(f"scorer EXPECTED_PATCH_MD5 is {m and m.group(1)}, refusing to overwrite with {pm}")
    score.write_text(s[:m.start(1)] + pm + s[m.end(1):])
    files = sorted(re.findall(r"^\+\+\+ b/(\S+)$", patch.read_text(), re.M))
    missing = [f for f in files if not (tree / f).is_file()]
    if missing:
        raise SystemExit(f"tree {tree} lacks {missing}")
    (V2 / "manifest/tree_m0e.md5").write_text("".join(f"{md5(tree / f)}  {f}\n" for f in files))
    for f, want in REUSED.items():
        if md5(REPO / f) != want:
            raise SystemExit(f"reused pin {f} changed")
    pins = "".join(f"{md5(V2 / f)}  {REL / f}\n" for f in OWN) + "".join(f"{w}  {f}\n" for f, w in REUSED.items())
    (V2 / "PINS_m0e.md5").write_text(pins)
    if any(V2.rglob("__pycache__")):
        raise SystemExit("a __pycache__ directory exists in the packet")
    skip = {"REPORT.md", "MD5SUMS_m0e"}
    rows = sorted(str(p.relative_to(V2)) for p in V2.rglob("*") if p.is_file() and str(p.relative_to(V2)) not in skip
                  and not str(p.relative_to(V2)).startswith("tests/out/"))
    (V2 / "MD5SUMS_m0e").write_text("".join(f"{md5(V2 / r)}  ./{r}\n" for r in rows))
    # verify
    for line in (V2 / "PINS_m0e.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(REPO / f) == h, f
    for line in (V2 / "MD5SUMS_m0e").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(V2 / f) == h, f
    v1 = REPO / "serving/m0e_20261105"
    for line in (v1 / "MD5SUMS_m0e").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(v1 / f) == h, f"v1 changed: {f}"
    assert md5(v1 / "PINS_m0e.md5") == "cdc3159e00e2ab93dca8d39631b91776", "v1 PINS changed"
    assert md5(v1 / "MD5SUMS_m0e") == "2cbaffd84b4c8784012c7602b84cf660", "v1 MD5SUMS changed"
    assert md5(v1 / "PREREG_m0e.md") == "58936cc66a758e6f051b2ee80c6f1ba8", "v1 PREREG changed"
    print(f"patch {pm} ({patch.stat().st_size} B); tree list {len(files)} files; PINS {len(OWN) + len(REUSED)} lines; "
          f"MD5SUMS {len(rows)} files")
    for n in ("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"):
        print(f"{md5(V2 / n)}  {REL / n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
