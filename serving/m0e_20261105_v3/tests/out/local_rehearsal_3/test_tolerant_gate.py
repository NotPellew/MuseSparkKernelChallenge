#!/usr/bin/env python3
"""CPU test of LOCAL REHEARSAL 3's tolerance (the same as rehearsal 2's) (tolerant_gate.py and the harness's gate wrapper), run before any GPU use.
The REAL sealed scorer (box/stage2b_score.py `arm`) judges fabricated records from tests/fixtures_stage2b.py; only then
does tolerant_gate.py decide. Cases: the rehearsal launcher finding alone is tolerated; with a wrong-package finding beside
it (a stock arm mapping the overlay, a patched arm running stock code), a different launcher md5, a not-fresh start, or a
missing record, it is not. The harness's bash wrapper is exercised with stub gates.
  python3 -I -B serving/m0e_20261105_v3/tests/out/local_rehearsal_3/test_tolerant_gate.py"""
import hashlib
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parents[2]
spec = importlib.util.spec_from_file_location("fx", M0E / "tests/fixtures_stage2b.py")
FX = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FX)
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        wrap = td / "scratch/stage2b/launch_rehearsal.sh"
        wrap.parent.mkdir(parents=True)
        wrap.write_text("#!/usr/bin/env bash\nexec bash launch_tiny.sh --mem-fraction-static 0.6 \"$@\"\n")
        wmd5 = hashlib.md5(wrap.read_bytes()).hexdigest()

        def case(name, arm, edit=None, md5=wmd5, drop_gate=False):
            root = td / name
            d, w = FX.build(root)
            for a in FX.S.ARMS:
                w["arms"][a]["rec"]["launcher"], w["arms"][a]["rec"]["launcher_md5"] = str(wrap), wmd5
            if edit:
                edit(w)
            FX.write(d, w)
            g = subprocess.run([sys.executable, "-I", str(M0E / "box/stage2b_score.py"), "arm", "--results", str(root), "--arm", arm],
                               capture_output=True, text=True, timeout=60)
            if drop_gate:
                (d / f"{arm}.gate.json").unlink()
            t = subprocess.run([sys.executable, "-I", str(HERE / "tolerant_gate.py"), "--gate", str(d / f"{arm}.gate.json"),
                                "--arm", arm, "--launcher", str(wrap), "--md5", md5], capture_output=True, text=True, timeout=30)
            return g.returncode, t.returncode, (g.stdout + " | " + t.stdout).strip()[-400:]

        g, t, out = case("only", "stock_a")
        check("T1 the real gate fails on the wrapper finding alone -> tolerated", g == 1 and t == 0 and "TOLERATED (" in out, out)
        g, t, out = case("stockb", "stock_b")
        check("T1b the same for stock_b", g == 1 and t == 0, out)

        def stock_maps_overlay(w):
            w["arms"]["stock_a"]["rec"]["proof"]["mapped_package_files"].append({"path": f"{FX.OVL}/{next(iter(FX.SO))}", "md5": "1" * 32})
        g, t, out = case("wrongpkg", "stock_a", stock_maps_overlay)
        check("T2 wrapper finding + a WRONG PACKAGE (stock arm maps the overlay) -> NOT tolerated, the run stops",
              g == 1 and t == 1 and "other package" in out, out)

        def patched_is_stock(w):
            w["arms"]["patched"]["rec"]["proof"]["mapped_package_files"] = [{"path": f"{FX.IMG}/{k}", "md5": v} for k, v in FX.SO.items()]
        g, t, out = case("patchedstock", "patched", patched_is_stock)
        check("T3 wrapper finding + the patched arm running stock code -> NOT tolerated", g == 1 and t == 1, out)

        def third(w):
            w["arms"]["stock_b"]["rec"]["proof"]["mapped_package_files"].append(
                {"path": "/opt/sglang/lib/python3.12/site-packages/sglang/srt/x.so", "md5": "6" * 32})
        g, t, out = case("third", "stock_b", third)
        check("T3b wrapper finding + a third sglang package -> NOT tolerated", g == 1 and t == 1 and "another sglang package" in out, out)
        g, t, out = case("md5", "stock_a", md5="0" * 32)
        check("T4 a launcher finding with another md5 than the wrapper's -> NOT tolerated (exact match only)", g == 1 and t == 1, out)

        def not_fresh(w):
            w["arms"]["stock_a"]["rec"]["before"]["port_open"] = True
        g, t, out = case("fresh", "stock_a", not_fresh)
        check("T5 wrapper finding + a server not started fresh -> NOT tolerated", g == 1 and t == 1, out)
        g, t, out = case("nogate", "stock_a", drop_gate=True)
        check("T6 no gate record -> NOT tolerated", t == 1 and "no readable gate record" in out, out)
        g, t, out = case("otherarm", "stock_b")
        r = subprocess.run([sys.executable, "-I", str(HERE / "tolerant_gate.py"), "--gate", str(td / "otherarm/02b_tiny/stock_b.gate.json"),
                            "--arm", "stock_a", "--launcher", str(wrap), "--md5", wmd5], capture_output=True, text=True, timeout=30)
        check("T7 another arm's gate record -> NOT tolerated", r.returncode == 1, r.stdout)
        # the harness's bash wrapper, with stub real gates
        sh = (HERE / "run_local_rehearsal_3.sh").read_text()
        i = sh.index("s2b_gate_arm() {  # REHEARSAL 2 tolerance")
        j = sh.index("\n}\n", i) + 3
        wrapper = sh[i:j]
        for label, real_rc, tol_rc, want in (("gate passes", 0, 1, 0), ("gate fails, tolerated", 1, 0, 0),
                                             ("gate fails, not tolerated", 1, 1, 1)):
            script = (f's2b_gate_arm_real() {{ return {real_rc}; }}\nD2B=$(mktemp -d); REH_LAUNCHER=/w; REH_MD5=m; HERE2=/h\n'
                      f'python3() {{ return {tol_rc}; }}\nsay() {{ :; }}\n{wrapper}\ns2b_gate_arm stock_a; echo "rc=$?"; rm -rf "$D2B"\n')
            out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30).stdout
            check(f"T8 harness wrapper: {label} -> returns {want}", f"rc={want}" in out, out.strip())
    n = sum(RESULTS)
    print(f"REHEARSAL2_TOLERANCE_TESTS {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
