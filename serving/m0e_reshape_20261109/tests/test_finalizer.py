#!/usr/bin/env python3
"""CPU test of tools/finalize_bounds.py on a fabricated artifact: refusals, then a real finalization whose tree differs
from the pre-run tree in exactly one source line, passes check_patch.py and keeps the device code identical.
v4 (Sol's v3 review, finalizer suggestion): bounds must be finite and positive, and finalizing needs a verified stage 3
PASS: the artifact is the results dir's own frozen Part A artifact, the run's summary says PASS, and the sealed scorer
rerun on a copy of that dir says PASS. The PASS dir is built with tests/fixtures_scorer.py's builders; its Part A values
are N = b / 2 and D = 2 b, so sqrt(N D) is exactly the literal bound b (power-of-two scaling is exact) and D / N = R = 4.
  CUDA_VISIBLE_DEVICES= .venv/bin/python -I -B serving/m0e_reshape_20261109/tests/test_finalizer.py"""
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
REPO = V2.parents[1]
RESULTS = []
BOUNDS = (0.02130155212, 0.000551237713)  # the literal bounds T4 asserts in the final tree


def load_fixtures():
    spec = importlib.util.spec_from_file_location("fixtures_scorer", HERE / "fixtures_scorer.py")
    fx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fx)
    return fx


def stage3_results(fx, d: Path, mutate=None) -> Path:
    """A complete stage 3 results dir as the box leaves it (the scorer's own artifact and summary)."""
    (nb, db), (ne, de) = ((b / 2, 2 * b) for b in BOUNDS)
    w, a, b = fx.warm_record(), fx.part_a_items(), fx.part_b_items()
    for r in list(a.values()) + list(b.values()):
        r["clean"]["small"] = {"bias": [nb * (-1) ** i for i in range(32)], "excess": [ne] * 32}
        for x in r["defects"]:
            if x["build"] == "small":
                if x["stat"] == "bias":
                    x["bias"] = math.copysign(db, x["bias"])
                else:
                    x["excess"] = de
    if mutate:
        mutate(w, a, b)
    fx.write(d, w, a, b)
    fx.S.final(d)
    return d


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def run(*args, **kw):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, **kw)


def prerun_patch(shipped: Path, out: Path) -> Path:
    """RESHAPE: the shipped reshaped patch already carries the bounds; the finalizer's input is the same patch with
    SMALL_BLOCK_BOUNDS back at None (and selftest.py's blob id recomputed), built with the finalizer's own helpers."""
    spec = importlib.util.spec_from_file_location("finalize_bounds", V2 / "tools/finalize_bounds.py")
    fb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fb)
    text = shipped.read_text()
    lines = text.split("\n")
    hits = [i for i, ln in enumerate(lines) if ln.startswith("+SMALL_BLOCK_BOUNDS: Optional[tuple] = (")]
    assert len(hits) == 1, hits
    old_blob = fb.blob_id(fb.new_file_text(text, fb.FILE))
    lines[hits[0]] = fb.OLD
    pre = "\n".join(lines)
    idx = [i for i, ln in enumerate(lines) if ln.startswith("index 0000000..") and i < hits[0]][-1]
    assert lines[idx] == f"index 0000000..{old_blob[:7]}", lines[idx]
    lines[idx] = f"index 0000000..{fb.blob_id(fb.new_file_text(pre, fb.FILE))[:7]}"
    out.write_text("\n".join(lines))
    return out


def tree_cuda_sha256(tree: Path) -> str:
    """RESHAPE: sha256 of the assembled CUDA source of a tree (its own build.py), instead of the M0d text proof."""
    spec = importlib.util.spec_from_file_location("wgs_build_t", tree / "python/sglang/srt/layers/moe/muse_spark_wgs/build.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    return hashlib.sha256(b.cuda_source().encode()).hexdigest()


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        patch = prerun_patch(V2 / "patch.diff", td / "prerun_patch.diff")  # RESHAPE
        md5 = hashlib.md5(patch.read_bytes()).hexdigest()
        cuda = "9956de6d50baabfbbaefac63b691b631536db891434db4ba2d5603db57dd1526"  # RESHAPE
        good = {"separable": True, "patch_md5": md5, "cuda_sha256": cuda, "bias": {"bound": 0.02130155212}, "excess": {"bound": 0.000551237713}}

        def art(d, name):
            p = td / name
            p.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
            return p, hashlib.sha256(p.read_bytes()).hexdigest()

        fx = load_fixtures()
        passdir = stage3_results(fx, td / "run_pass")
        fin = [sys.executable, "-I", V2 / "tools/finalize_bounds.py", "--patch", patch, "--results", passdir]
        p, sha = art(good, "good.json")
        for label, args in (("a wrong artifact hash", ["--patch-md5", md5, "--artifact", p, "--artifact-sha256", "0" * 64]),
                            ("a wrong pre-run patch md5", ["--patch-md5", "f" * 32, "--artifact", p, "--artifact-sha256", sha])):
            r = run(*fin, *args, "--out", td / "x")
            check(f"T1 refuses {label}", r.returncode != 0 and "REFUSED" in r.stderr + r.stdout)
        for label, bad in (("an artifact that is not separable", {**good, "separable": False}),
                           ("an artifact bound to another patch", {**good, "patch_md5": "a" * 32}),
                           ("an artifact bound to another CUDA", {**good, "cuda_sha256": "b" * 64})):
            q, qs = art(bad, "bad.json")
            r = run(*fin, "--patch-md5", md5, "--artifact", q, "--artifact-sha256", qs, "--out", td / "x")
            check(f"T1 refuses {label}", r.returncode != 0 and "REFUSED" in r.stderr + r.stdout)
        # ---- v4: the bound domain (Sol: a negative bound and infinity were accepted by the v3 CLI)
        for label, stat, v in (("a negative bias bound", "bias", -0.02), ("an infinite excess bound", "excess", float("inf")),
                               ("a NaN bias bound", "bias", float("nan")), ("a zero excess bound", "excess", 0.0)):
            q, qs = art({**good, stat: {"bound": v}}, "bad.json")
            r = run(*fin, "--patch-md5", md5, "--artifact", q, "--artifact-sha256", qs, "--out", td / "x")
            check(f"F1 refuses {label}", r.returncode != 0 and "REFUSED" in r.stderr + r.stdout and "bound" in r.stderr + r.stdout,
                  (r.returncode, (r.stdout + r.stderr)[-160:]))
        # ---- v4: a verified stage 3 PASS is a precondition
        pa = passdir / "10_part_a/small_bounds.json"
        pas = hashlib.sha256(pa.read_bytes()).hexdigest()

        def refused(label, results, artifact=pa, sha_=pas, need="REFUSED"):
            r = run(sys.executable, "-I", V2 / "tools/finalize_bounds.py", "--patch", patch, "--results", results,
                    "--patch-md5", md5, "--artifact", artifact, "--artifact-sha256", sha_, "--out", td / "x")
            check(f"F2 refuses {label}", r.returncode != 0 and need in r.stderr + r.stdout, (r.returncode, (r.stdout + r.stderr)[-200:]))
        refused("a results dir with no stage 3 record (no PASS)", td / "nowhere")
        faildir = stage3_results(fx, td / "run_fail", lambda w, a, b: b[fx.B[4]]["defects"][3].update(excess=0.001))
        fa = faildir / "10_part_a/small_bounds.json"
        refused("a stage 3 FAIL (a missed required defect)", faildir, fa, hashlib.sha256(fa.read_bytes()).hexdigest())
        s = json.loads((faildir / "summary.json").read_text())
        (faildir / "summary.json").write_text(json.dumps({**s, "verdict": "PASS", "exit": 0, "findings": []}))
        refused("a FAIL run whose recorded summary was edited to PASS (the scorer's recomputation decides)", faildir, fa,
                hashlib.sha256(fa.read_bytes()).hexdigest(), need="recomputation")
        refused("an artifact that is not the PASS run's own frozen Part A artifact", passdir, p, sha)
        r = run(*fin, "--patch-md5", md5, "--artifact", pa, "--artifact-sha256", pas, "--out", td / "final")
        check("T2 finalizes the fabricated artifact", r.returncode == 0, (r.stdout + r.stderr)[-300:])
        ident = json.loads((td / "final/FINAL_IDENTITY.json").read_text())
        check("T2 exactly two patch lines change (the index line and the bounds line)", len(ident["changed_patch_lines"]) == 2,
              [c["final"] for c in ident["changed_patch_lines"]])
        trees = {}
        for name, pt in (("pre", patch), ("final", td / "final/patch.diff")):
            t = td / f"tree_{name}"
            t.mkdir()
            rr = run("bash", V2 / "tests/make_tree.sh", t, pt)
            check(f"T3 the {name} patch applies to the a55ab7d5 base with whitespace errors fatal", rr.returncode == 0, rr.stderr[-200:])
            trees[name] = t
        diff = run("diff", "-r", trees["pre"], trees["final"])
        lines = [ln for ln in diff.stdout.splitlines() if ln.startswith(("<", ">"))]
        check("T4 the trees differ in exactly one source line, the SMALL_BLOCK_BOUNDS assignment",
              len(lines) == 2 and lines[0].startswith("< SMALL_BLOCK_BOUNDS") and "(0.02130155212, 0.000551237713)" in lines[1], lines)
        sys.path.insert(0, str(REPO / "serving/tools"))
        import check_patch  # noqa: E402

        rep = check_patch.check((td / "final/patch.diff").read_text())
        check("T5 the final patch passes check_patch.py (409,600-byte limit)", rep.ok, {"bytes": rep.size, "violations": rep.violations})
        # RESHAPE: the M0d text proof does not apply to the reshaped source; the finalizer must leave the CUDA untouched
        shas = {k: tree_cuda_sha256(t) for k, t in trees.items()}
        check("T6 the final tree's assembled CUDA equals the pre-run tree's and the bound CUDA sha256",
              shas["pre"] == shas["final"] == cuda, shas)
        sums = (td / "final/MD5SUMS").read_text()
        check("T7 the output seals cover the final patch and the identity record", "patch.diff" in sums and "FINAL_IDENTITY.json" in sums)
    n = sum(RESULTS)
    print(f"M0E_FINALIZER_TESTS {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
