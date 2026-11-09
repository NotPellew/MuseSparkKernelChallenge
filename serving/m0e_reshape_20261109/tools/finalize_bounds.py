#!/usr/bin/env python3
"""Deterministic path from a smoke-test artifact to final bytes (PREREG_m0e.md section 5). Stdlib only.

  python3 -I finalize_bounds.py --patch PRE.diff --patch-md5 MD5 --artifact small_bounds.json --artifact-sha256 SHA
                               --results STAGE3_RESULTS --out DIR

Refuses unless: the pre-run patch has the given md5; the artifact has the given SHA256, says separable, and is bound
to that patch md5 and to M0d's CUDA SHA256; both bounds are finite and strictly positive (v4); and the stage 3 run it
comes from is a VERIFIED PASS (v4): the artifact's bytes are exactly STAGE3_RESULTS/10_part_a/small_bounds.json, the run's
own summary.json says PASS (exit 0), and this packet's sealed scorer (box/m0e_score.py final), rerun on a private copy of
STAGE3_RESULTS, also returns PASS. Hash equality alone is not that evidence. It then changes exactly one line of the patch, the
`SMALL_BLOCK_BOUNDS: Optional[tuple] = None` line of selftest.py, to the artifact's exact (bias, excess) tuple (repr
round-trips each float exactly), recomputes that file's blob id on its index line, and writes:
  DIR/patch.diff, DIR/FINAL_IDENTITY.json (both identities, the bounds, the one-line diff), DIR/MD5SUMS.
Changing nothing else is asserted; tests/test_finalizer.py then checks the tree, the patch rules and the CUDA.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

CUDA_SHA256 = "9956de6d50baabfbbaefac63b691b631536db891434db4ba2d5603db57dd1526"  # RESHAPE: the reshaped CUDA source
FILE = "python/sglang/srt/layers/moe/muse_spark_wgs/selftest.py"
OLD = "+SMALL_BLOCK_BOUNDS: Optional[tuple] = None"


def new_file_text(patch: str, path: str) -> str:
    """The content of a new file in a unified diff (its added lines)."""
    start = patch.index(f"+++ b/{path}\n")
    out = []
    for line in patch[start:].split("\n")[2:]:
        if line.startswith("diff --git"):
            break
        if line.startswith("+"):
            out.append(line[1:])
    return "\n".join(out) + "\n"


def blob_id(text: str) -> str:
    data = text.encode()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def finalize(pre: str, art: dict) -> tuple:
    bounds = (float(art["bias"]["bound"]), float(art["excess"]["bound"]))
    if not all(float(repr(b)) == b for b in bounds):
        raise SystemExit("a bound does not round-trip through repr")
    new_line = f"+SMALL_BLOCK_BOUNDS: Optional[tuple] = ({bounds[0]!r}, {bounds[1]!r})"
    lines = pre.split("\n")
    hits = [i for i, ln in enumerate(lines) if ln == OLD]
    if len(hits) != 1:
        raise SystemExit(f"want exactly one '{OLD}' line, found {len(hits)}")
    old_blob = blob_id(new_file_text(pre, FILE))
    lines[hits[0]] = new_line
    final = "\n".join(lines)
    new_blob = blob_id(new_file_text(final, FILE))
    idx = [i for i, ln in enumerate(lines) if ln.startswith("index 0000000..") and i < hits[0]][-1]
    if lines[idx] != f"index 0000000..{old_blob[:7]}":
        raise SystemExit(f"selftest.py index line {lines[idx]!r} does not match its content ({old_blob[:7]})")
    lines[idx] = f"index 0000000..{new_blob[:7]}"
    final = "\n".join(lines)
    changed = [(i, a, b) for i, (a, b) in enumerate(zip(pre.split("\n"), final.split("\n"))) if a != b]
    if len(final.split("\n")) != len(pre.split("\n")) or [i for i, _, _ in changed] != sorted([idx, hits[0]]):
        raise SystemExit("finalizing changed more than the index line and the bounds line")
    return final, bounds, changed


def bounds_problem(art: dict):
    """v4: None if both bounds are finite numbers > 0, else the reason (a negative, zero, NaN or infinite bound)."""
    for stat in ("bias", "excess"):
        v = (art.get(stat) or {}).get("bound") if isinstance(art.get(stat), dict) else None
        if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0):
            return f"the {stat} bound {v!r} is not a finite positive number"
    return None


def verified_pass(results: Path, art_bytes: bytes):
    """v4: None if `results` is a verified stage 3 PASS whose frozen Part A artifact is exactly `art_bytes`, else why not."""
    frozen = results / "10_part_a" / "small_bounds.json"
    if not frozen.is_file() or frozen.read_bytes() != art_bytes:
        return f"the artifact is not the frozen Part A artifact of the stage 3 results {results}"
    try:
        rec = json.loads((results / "summary.json").read_text())
    except (OSError, ValueError):
        rec = None
    if not isinstance(rec, dict) or rec.get("verdict") != "PASS" or rec.get("exit") != 0:
        return f"the run's recorded stage 3 verdict is {(rec or {}).get('verdict') if isinstance(rec, dict) else 'missing'}, not PASS"
    sys.dont_write_bytecode = True  # never leave a __pycache__ in the sealed packet
    spec = importlib.util.spec_from_file_location("m0e_score", Path(__file__).resolve().parent.parent / "box/m0e_score.py")
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    with tempfile.TemporaryDirectory() as td:
        copy = Path(td) / "results"
        shutil.copytree(results, copy, symlinks=True)
        with contextlib.redirect_stdout(sys.stderr):
            code = score.final(copy)
    if code != 0:
        return f"the sealed scorer's recomputation on a copy of the results is exit {code}, not PASS"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", required=True)
    ap.add_argument("--patch-md5", required=True)
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--artifact-sha256", required=True)
    ap.add_argument("--results", required=True, help="the stage 3 results dir whose verified PASS produced the artifact")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pre_bytes, art_bytes = Path(a.patch).read_bytes(), Path(a.artifact).read_bytes()
    if hashlib.md5(pre_bytes).hexdigest() != a.patch_md5:
        raise SystemExit("REFUSED: the pre-run patch md5 differs from the one given")
    if hashlib.sha256(art_bytes).hexdigest() != a.artifact_sha256:
        raise SystemExit("REFUSED: the artifact SHA256 differs from the one given")
    art = json.loads(art_bytes)
    if art.get("separable") is not True:
        raise SystemExit("REFUSED: the artifact is not separable")
    if art.get("patch_md5") != a.patch_md5 or art.get("cuda_sha256") != CUDA_SHA256:
        raise SystemExit(f"REFUSED: the artifact is bound to patch {art.get('patch_md5')} / CUDA {art.get('cuda_sha256')}")
    why = bounds_problem(art) or verified_pass(Path(a.results), art_bytes)
    if why:
        raise SystemExit(f"REFUSED: {why}")
    final, bounds, changed = finalize(pre_bytes.decode(), art)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "patch.diff").write_text(final)
    ident = {"pre_patch": {"md5": a.patch_md5, "sha256": hashlib.sha256(pre_bytes).hexdigest()},
             "final_patch": {"md5": hashlib.md5(final.encode()).hexdigest(), "sha256": hashlib.sha256(final.encode()).hexdigest(),
                             "bytes": len(final.encode())},
             "artifact_sha256": a.artifact_sha256, "bounds": list(bounds), "cuda_sha256": CUDA_SHA256,
             "changed_patch_lines": [{"line": i + 1, "pre": x, "final": y} for i, x, y in changed]}
    (out / "FINAL_IDENTITY.json").write_text(json.dumps(ident, indent=1) + "\n")
    sums = "".join(f"{hashlib.md5((out / n).read_bytes()).hexdigest()}  {n}\n" for n in ("FINAL_IDENTITY.json", "patch.diff"))
    (out / "MD5SUMS").write_text(sums)
    print(json.dumps({"final_patch_md5": ident["final_patch"]["md5"], "bounds": list(bounds), "changed_lines": len(changed)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
