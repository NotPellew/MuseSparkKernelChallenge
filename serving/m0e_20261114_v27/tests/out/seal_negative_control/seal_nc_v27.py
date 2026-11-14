#!/usr/bin/env python3
"""Negative control for tools/seal_v27.py (outside the seal; tests/out). In a scratch MIRROR of the needed repo paths (the
real packets are never touched), the unmodified mirror must seal with the same three md5s as the real packet, and every
mutant must be REFUSED. Each mutant gets a fresh mirror. For mutants of re-pinned or unchanged files the recorded diff is
then regenerated and the seal must STILL refuse (its semantic checks alone); hand-changed and added files are held by the
recorded diff (and their meaning by the runner's suites), so for them the plain refusal is what is tested.
  SGL_REPO=<repo with 297e54fd> python3 -I -B seal_nc_v27.py <repo root> <empty scratch dir> <PREREG md5> <PINS md5> <MD5SUMS md5>
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO, SCR = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
WANT = sys.argv[3:6]
P = "serving/m0e_20261114_v27"
NEED = (["serving/m0e_20261105"] + [f"serving/m0e_20261105_v{i}" for i in range(2, 13)]
        + [f"serving/m0e_20261109_v{i}" for i in range(13, 17)]
        + ["serving/m0e_20261110_v17", "serving/m0e_20261110_v18", "serving/m0e_20261110_v19", "serving/m0e_20261110_v20",
           "serving/m0e_20261110_v21", "serving/m0e_20261110_v22", "serving/m0e_20261111_v23", "serving/m0e_20261113_v24", "serving/m0e_20261113_v25", "serving/m0e_20261114_v26", P, "dev/research/timing_table/tools", "serving/m0e_v2_20261111",
           "serving/m0e_v2b_20261111", "serving/m0e_v2c_20261111", "serving/m0e_v2d_20261113", "serving/m0e_v2e_20261114", "serving/m0e_rebase_297e54fd_20261110",
           "serving/m0_20261104_realprobe", "serving/m0_20261104_gate", "serving/tools/tiny_muse", "serving/tools/tiny_muse_297e54fd",
           "serving/m0e_reshape_20261109_v2", "serving/m0e_reshape_20261109_v3", "serving/m0e_reshape_20261109_v4",
           "serving/release_m0d_20261104", "serving/m0e_20261112_ev4", "problems/moe_w4a16/pubbase_20261102/keell",
           "h200/results/gate_20261104T190317Z/raw_results/03_measure/run/items"])


def mirror(root: Path):
    for n in NEED:
        if (REPO / n).is_dir():
            shutil.copytree(REPO / n, root / n, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.rmtree(root / P / "tests/out", ignore_errors=True)


def run(root: Path, *args):
    r = subprocess.run([sys.executable, "-I", "-B", str(root / P / args[0]), *args[1:]], capture_output=True, text=True, timeout=900)
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()


def edit(path: Path, old: str, new: str):
    s = path.read_text()
    assert s.count(old) >= 1, (path, old)
    path.write_text(s.replace(old, new, 1))


# (name, file, old, new, kind): kind "regen" = re-pinned / unchanged file (refused also with the diff regenerated);
# "plain" = a hand-changed or added file, or the diff itself; "repin" = edit, then repin --write and the diff regenerated
MUTANTS = [
    ("M1 B1's exact comparison loosened to a tolerance (box/v2e_score.py, a hand-changed file)", "box/v2e_score.py",
     "            if pairs[first][k] != p[k]:", "            if abs(pairs[first][k] - p[k]) > 1e-3 * abs(p[k]):", "plain"),
    ("M2 the runner's ff_v26_v2e_score_sol_controls removed (re-pinned)", "tools/run_tests_v27.sh",
     "control ff_v26_v2e_score_sol_controls ", "# control ff_v26_v2e_score_sol_controls ", "regen"),
    ("M3 E1 removed from the memory report (a hand-changed file)", "box/mem_report.py",
     '    if not (p2e["max_allocated"] == p2["max_allocated"] and p2e["max_reserved"] == p2["max_reserved"]):',
     '    if False:', "plain"),
    ("M4 M1's U bound raised (box/v2e_score.py; re-pinned, diff regenerated: the seal's M1 check)", "box/v2e_score.py",
     'M1_ANALYTIC = {"U": 405_996_032,', 'M1_ANALYTIC = {"U": 455_996_032,', "repin"),
    ("M5 B2's bound loosened (2^-10 -> 2^-8; a hand-changed file)", "box/v2e_score.py", "B2_D = 2.0**-10", "B2_D = 2.0**-8", "plain"),
    ("M6 patch.diff gains a byte", "patch.diff", None, None, "regen"),
    ("M7 stage 3's window widened in the stop plan (v26's bytes)", "box/operator/stop_plan.py", "S3_WINDOW = 1500", "S3_WINDOW = 2000", "regen"),
    ("M8 SESSION_DIFF.md's section 26 edited (only the title and section 27 may change)", "box/operator/SESSION_DIFF.md",
     "- **No session code change.** `session.py`, `remote_preflight.sh`", "- **No session code change (edited).** `session.py`, `remote_preflight.sh`", "regen"),
    ("M9 the recorded diff edited", "tools/v26_to_v27.diff", "# CHANGED box/mem_report.py", "# CHANGED box/mem_report.py (edited)", "plain"),
    ("M10 the cap raised in the PREREG template (re-pinned, diff regenerated)", "tools/prereg_v27_section0.md", "**Cap: 60 GPU-min**", "**Cap: 90 GPU-min**", "repin"),
    ("M11 the memory scope sentence changed in the PREREG template (re-pinned, diff regenerated)", "tools/prereg_v27_section0.md",
     "No further\ninvariant on a diagnostic is added.", "Further\ninvariants on diagnostics may be added.", "repin"),
    ("M12 B3's rule text changed in the PREREG template (re-pinned, diff regenerated)", "tools/prereg_v27_section0.md",
     "**A wrong tree or configuration is INVALID;", "**A wrong tree or configuration is INCOMPLETE;", "repin"),
    ("M13 11cb23e8 planted in box/v2e_probe.py (a hand-changed file; diff regenerated)", "box/v2e_probe.py",
     "SEED = 20261114\n", "SEED = 20261114\nOLD = \"11cb23e8d49abd6c166fbf2f553a08b0\"\n", "repin"),
    ("M14 an extension item swapped in items_ext.json (v26's bytes)", "manifest/items_ext.json", '"tag": "L38.r1"', '"tag": "L38.r2"', "regen"),
    ("M15 the stage 3 probe (v25's bytes) changed", "box/m0e_probe.py", "EXPERT_P, ROW_P = 5, 7", "EXPERT_P, ROW_P = 5, 8", "regen"),
    ("M16 v26's sealed MD5SUMS edited (in the mirror)", "../m0e_20261114_v26/MD5SUMS_m0e", None, None, "plain"),
]


def main() -> int:
    ok = []
    base = SCR / "clean"
    mirror(base)
    rc, out = run(base, "tools/seal_v27.py")
    got = [ln.split()[0] for ln in out[-3:]]
    good = rc == 0 and got == WANT
    ok.append(good)
    print(f"{'OK  ' if good else 'FAIL'} C0 the unmodified mirror seals with the real packet's md5s {got}  [{(out[-4] if len(out) > 3 else out)}]"[:600])
    (base / P / "box/verdicts.py").chmod(0o600)
    rc, out = run(base, "tools/seal_v27.py")
    got2 = [ln.split()[0] for ln in out[-3:]]
    mode = oct((base / P / "box/verdicts.py").stat().st_mode & 0o777)
    good = rc == 0 and got2 == WANT and mode == "0o644"
    ok.append(good)
    print(f"{'OK  ' if good else 'FAIL'} C1 a 0600 file: the seal makes it a+r (now {mode}) and seals with the same md5s")
    shutil.rmtree(base)
    for i, (name, f, old, new, kind) in enumerate(MUTANTS):
        root = SCR / f"m{i}"
        mirror(root)
        p = root / P / f
        if old is None and new == "M1_UNSET":
            txt = p.read_text()
            a = txt.index("M1_ANALYTIC = {")
            b = txt.index("}", a) + 1
            p.write_text(txt[:a] + 'M1_ANALYTIC = {"U": None, "A": None}' + txt[b:])
        elif old is None and new is None:
            p.write_bytes(p.read_bytes() + b"\n")
        elif old is None:
            shutil.copyfile(root / P / new, p)
        else:
            edit(p, old, new)
        if kind == "repin":
            run(root, "tools/repin_v27.py", "--write")
            run(root, "tools/seal_v27.py", "--write-diff")
        rc, out = run(root, "tools/seal_v27.py")
        refused = rc != 0 and any(ln.startswith("REFUSED:") for ln in out)
        ok.append(refused)
        print(f"{'OK  ' if refused else 'FAIL'} {name}: {'REFUSED' if refused else 'NOT refused'}  [{(out[-1] if out else '')[:200]}]")
        if kind == "regen":
            run(root, "tools/seal_v27.py", "--write-diff")
            rc, out = run(root, "tools/seal_v27.py")
            sem = rc != 0 and any(ln.startswith("REFUSED:") and "v26_to_v27.diff" not in ln for ln in out)
            ok.append(sem)
            print(f"{'OK  ' if sem else 'FAIL'} {name.split()[0]}b the same with the diff regenerated: "
                  f"{'REFUSED' if sem else 'NOT refused'}  [{(out[-1] if out else '')[:200]}]")
        shutil.rmtree(root)
    root = SCR / "prov"
    mirror(root)
    r = subprocess.run([sys.executable, "-I", "-B", str(root / P / "tools/seal_v27.py")], capture_output=True, text=True, timeout=900,
                       env={**__import__("os").environ, "REPIN_NFIX": "117"})
    refused = r.returncode != 0 and "REFUSED: REPIN_NFIX is set" in (r.stdout + r.stderr)
    ok.append(refused)
    print(f"{'OK  ' if refused else 'FAIL'} M17 a provisional re-pin (REPIN_NFIX set): {'REFUSED' if refused else 'NOT refused'}")
    shutil.rmtree(root)
    print(f"SEAL_NEGATIVE_CONTROL {sum(ok)}/{len(ok)} OK")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
