#!/usr/bin/env python3
"""CPU test of tools/finalize_bounds.py on a fabricated artifact: refusals, then a real finalization whose tree differs
from the pre-run tree in exactly one source line, passes check_patch.py and keeps the device code identical.
  CUDA_VISIBLE_DEVICES= .venv/bin/python -I -B serving/m0e_20261105_v3/tests/test_finalizer.py"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
REPO = V2.parents[1]
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def run(*args, **kw):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, **kw)


def main() -> int:
    patch = V2 / "patch.diff"
    md5 = hashlib.md5(patch.read_bytes()).hexdigest()
    cuda = "2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527"
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        good = {"separable": True, "patch_md5": md5, "cuda_sha256": cuda, "bias": {"bound": 0.02130155212}, "excess": {"bound": 0.000551237713}}

        def art(d, name):
            p = td / name
            p.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
            return p, hashlib.sha256(p.read_bytes()).hexdigest()

        fin = [sys.executable, "-I", V2 / "tools/finalize_bounds.py", "--patch", patch]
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
        r = run(*fin, "--patch-md5", md5, "--artifact", p, "--artifact-sha256", sha, "--out", td / "final")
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
        pr = run(sys.executable, "-I", "-B", V2 / "tests/prove_device_code.py", "--tree", trees["final"], "--out", td / "proof.json")
        verdict = json.loads((td / "proof.json").read_text())["verdict"] if (td / "proof.json").exists() else pr.stderr[-300:]
        check("T6 the device-code proof on the final tree is still IDENTICAL (all six builds)", verdict == "IDENTICAL", verdict)
        sums = (td / "final/MD5SUMS").read_text()
        check("T7 the output seals cover the final patch and the identity record", "patch.diff" in sums and "FINAL_IDENTITY.json" in sums)
    n = sum(RESULTS)
    print(f"M0E_FINALIZER_TESTS {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
