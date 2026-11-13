#!/usr/bin/env python3
"""Negative control for tools/seal_v25.py (outside the seal; tests/out). In a scratch MIRROR of the needed repo paths (the
real packets are never touched), the unmodified mirror must seal with the same three md5s as the real packet, and every
mutant must be REFUSED. Each mutant gets a fresh mirror. For mutants of re-pinned or unchanged files the recorded diff is
then regenerated and the seal must STILL refuse (its semantic checks alone); hand-changed and added files are held by the
recorded diff (and their meaning by the runner's suites), so for them the plain refusal is what is tested.
  SGL_REPO=<repo with 297e54fd> python3 -I -B seal_nc_v25.py <repo root> <empty scratch dir> <PREREG md5> <PINS md5> <MD5SUMS md5>
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO, SCR = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
WANT = sys.argv[3:6]
P = "serving/m0e_20261113_v25"
NEED = (["serving/m0e_20261105"] + [f"serving/m0e_20261105_v{i}" for i in range(2, 13)]
        + [f"serving/m0e_20261109_v{i}" for i in range(13, 17)]
        + ["serving/m0e_20261110_v17", "serving/m0e_20261110_v18", "serving/m0e_20261110_v19", "serving/m0e_20261110_v20",
           "serving/m0e_20261110_v21", "serving/m0e_20261110_v22", "serving/m0e_20261111_v23", "serving/m0e_20261113_v24", P, "serving/m0e_v2_20261111",
           "serving/m0e_v2b_20261111", "serving/m0e_v2c_20261111", "serving/m0e_v2d_20261113", "serving/m0e_rebase_297e54fd_20261110",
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


NEW = "11cb23e8d49abd6c166fbf2f553a08b0"
OLD = "75f5bab8c5508f7b3e2645d2ce5fa42a"
# (name, file, old, new, kind): kind "regen" = re-pinned / unchanged file (refused also with the diff regenerated);
# "plain" = a hand-changed or added file, or the diff itself; "repin" = edit, then repin --write and the diff regenerated
MUTANTS = [
    ("M1 the report's 0 <= allocated <= reserved rule dropped (a hand-changed file)", "box/mem_report.py",
     '(0 <= a <= r, f"0 <= allocated {a} <= reserved {r}")', '(True, f"0 <= allocated {a} <= reserved {r}")', "plain"),
    ("M2 the report's residency check dropped (a hand-changed file)", "box/mem_report.py",
     'elif not p1["allocated"] - p0["allocated"] >= sum(per_layer):', 'elif False:', "plain"),
    ("M3 the runner's Sol-B1 fail-first control removed (re-pinned)", "tools/run_tests_v25.sh", "control ff_v24_mem_report_sol_b1 ", "# control ff_v24_mem_report_sol_b1 ", "regen"),
    ("M4 the launcher (v24's bytes) gains a comment", "box/run_m0e.sh", "mem_part() {  # report only", "mem_part() {  # x report only", "regen"),
    ("M5 the memory probe (v24's bytes) changed", "box/mem_probe.py", "N_LOCAL = 32", "N_LOCAL = 31", "regen"),
    ("M6 patch.diff gains a byte", "patch.diff", None, None, "regen"),
    ("M7 the sync list drops a test (v24's bytes)", "box/operator/SYNC_FILES.txt", f"{P}/tests/test_mem_section.py\n", "", "regen"),
    ("M8 SESSION_DIFF.md (v24's bytes) edited", "box/operator/SESSION_DIFF.md", "## 24. v24", "## 24. v24 (edited)", "regen"),
    ("M9 the recorded diff edited", "tools/v24_to_v25.diff", "# CHANGED box/mem_report.py", "# CHANGED box/mem_report.py (edited)", "plain"),
    ("M10 the GO's cap raised in the PREREG template (re-pinned, diff regenerated)", "tools/prereg_v25_section0.md", "Cap 60 GPU-min;", "Cap 90 GPU-min;", "repin"),
    ("M11 a consistency rule removed from the PREREG template (re-pinned, diff regenerated)", "tools/prereg_v25_section0.md",
     "- reserved <= total - free (the process's", "- reserved and free unrelated (the process's", "repin"),
    ("M12 the round-cap sentence removed from the PREREG template (re-pinned, diff regenerated)", "tools/prereg_v25_section0.md",
     "the question goes to Fable 5.2", "the question goes to Yannic", "repin"),
    ("M13 75f5bab8 planted in box/mem_report.py (a hand-changed file; diff regenerated)", "box/mem_report.py",
     "OUTSIDE_TOL = 32 * MiB\n", f"OUTSIDE_TOL = 32 * MiB\nV2C = \"{OLD}\"\n", "repin"),
]


def main() -> int:
    ok = []
    base = SCR / "clean"
    mirror(base)
    rc, out = run(base, "tools/seal_v25.py")
    got = [ln.split()[0] for ln in out[-3:]]
    good = rc == 0 and got == WANT
    ok.append(good)
    print(f"{'OK  ' if good else 'FAIL'} C0 the unmodified mirror seals with the real packet's md5s {got}  [{(out[-4] if len(out) > 3 else out)}]"[:600])
    (base / P / "box/verdicts.py").chmod(0o600)
    rc, out = run(base, "tools/seal_v25.py")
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
        if old is None and new is None:
            p.write_bytes(p.read_bytes() + b"\n")
        elif old is None:
            shutil.copyfile(root / P / new, p)
        else:
            edit(p, old, new)
        if kind == "repin":
            run(root, "tools/repin_v25.py", "--write")
            run(root, "tools/seal_v25.py", "--write-diff")
        rc, out = run(root, "tools/seal_v25.py")
        refused = rc != 0 and any(ln.startswith("REFUSED:") for ln in out)
        ok.append(refused)
        print(f"{'OK  ' if refused else 'FAIL'} {name}: {'REFUSED' if refused else 'NOT refused'}  [{(out[-1] if out else '')[:200]}]")
        if kind == "regen":
            run(root, "tools/seal_v25.py", "--write-diff")
            rc, out = run(root, "tools/seal_v25.py")
            sem = rc != 0 and any(ln.startswith("REFUSED:") and "v24_to_v25.diff" not in ln for ln in out)
            ok.append(sem)
            print(f"{'OK  ' if sem else 'FAIL'} {name.split()[0]}b the same with the diff regenerated: "
                  f"{'REFUSED' if sem else 'NOT refused'}  [{(out[-1] if out else '')[:200]}]")
        shutil.rmtree(root)
    print(f"SEAL_NEGATIVE_CONTROL {sum(ok)}/{len(ok)} OK")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
