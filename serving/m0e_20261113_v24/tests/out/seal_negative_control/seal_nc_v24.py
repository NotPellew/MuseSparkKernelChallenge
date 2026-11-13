#!/usr/bin/env python3
"""Negative control for tools/seal_v24.py (outside the seal; tests/out). In a scratch MIRROR of the needed repo paths (the
real packets are never touched), the unmodified mirror must seal with the same three md5s as the real packet, and every
mutant must be REFUSED. Each mutant gets a fresh mirror. For mutants of re-pinned or unchanged files the recorded diff is
then regenerated and the seal must STILL refuse (its semantic checks alone); hand-changed and added files are held by the
recorded diff (and their meaning by the runner's suites), so for them the plain refusal is what is tested.
  SGL_REPO=<repo with 297e54fd> python3 -I -B seal_nc_v24.py <repo root> <empty scratch dir> <PREREG md5> <PINS md5> <MD5SUMS md5>
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO, SCR = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
WANT = sys.argv[3:6]
P = "serving/m0e_20261113_v24"
NEED = (["serving/m0e_20261105"] + [f"serving/m0e_20261105_v{i}" for i in range(2, 13)]
        + [f"serving/m0e_20261109_v{i}" for i in range(13, 17)]
        + ["serving/m0e_20261110_v17", "serving/m0e_20261110_v18", "serving/m0e_20261110_v19", "serving/m0e_20261110_v20",
           "serving/m0e_20261110_v21", "serving/m0e_20261110_v22", "serving/m0e_20261111_v23", P, "serving/m0e_v2_20261111",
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
    ("M1 the stage 2b scorer's pin back to 75f5bab8", "box/stage2b_score.py", f'PATCH_MD5 = "{NEW}"', f'PATCH_MD5 = "{OLD}"', "regen"),
    ("M2 the stage 3 scorer's pin back to 75f5bab8", "box/m0e_score.py", f'EXPECTED_PATCH_MD5 = "{NEW}"', f'EXPECTED_PATCH_MD5 = "{OLD}"', "regen"),
    ("M3 the launcher's tree md5s replaced by v2c's", "manifest/tree_m0e.md5", None, "manifest/tree_v2c.md5", "regen"),
    ("M4 the runner's v2d stage-1 count changed", "tools/run_tests_v24.sh", "suite v2_stage1 '^STAGE1_SUITES PASS", "suite v2_stage1 '^STAGE1_SUITES  PASS", "regen"),
    ("M5 a sealed test file no longer synced", "box/operator/SYNC_FILES.txt", f"{P}/tests/test_mem_section.py\n", "", "regen"),
    ("M6 flow.sh (declared SAME) gains a comment", "box/flow.sh", "flow_main() {", "flow_main() {  # x", "regen"),
    ("M7 verdicts.py (SAME) names 75f5bab8 in a comment", "box/verdicts.py", "import json\n", f"import json  # {OLD}\n", "regen"),
    ("M8 the memory call made fatal (`mem_part || true` -> `mem_part`)", "box/run_m0e.sh", "  mem_part || true ", "  mem_part ", "plain"),
    ("M9 LAUNCH_WINDOW back to 3520 in the stop plan", "box/operator/stop_plan.py", "LAUNCH_WINDOW = 1890", "LAUNCH_WINDOW = 3520", "plain"),
    ("M10 the memory report's load-time bound widened (1.15 -> 1.5)", "box/mem_report.py", 'l3 = d["hook"] <= 1.15 * c["hook"]', 'l3 = d["hook"] <= 1.5 * c["hook"]', "plain"),
    ("M11 the recorded diff edited", "tools/v23_to_v24.diff", "# CHANGED box/run_m0e.sh", "# CHANGED box/run_m0e.sh (edited)", "plain"),
    ("M12 the GO's cap raised in the PREREG template (re-pinned, diff regenerated)", "tools/prereg_v24_section0.md", "Cap 60 GPU-min.", "Cap 90 GPU-min.", "repin"),
    ("M13 75f5bab8 planted in box/mem_report.py (an added file; diff regenerated)", "box/mem_report.py",
     "N_MIN = 12\n", f"N_MIN = 12\nV2C = \"{OLD}\"\n", "repin"),
    ("M15 the v2c arm's patch replaced by v2d's (the PINS line would then show no v2c; the re-pin also differs)", "manifest/v2c_patch.diff",
     None, "patch.diff", "regen"),
    ("M16 line 3's bound widened in PREREG's template (1.15 -> 1.5; re-pinned, diff regenerated)", "tools/prereg_v24_section0.md",
     "<= 1.15 x v2c's", "<= 1.5 x v2c's", "repin"),
    ("M14 the memory part's prediction removed from PREREG's template (re-pinned, diff regenerated)", "tools/prereg_v24_section0.md",
     "stranded within 10 % of (N - 1) x 232 MiB", "stranded within 25 % of (N - 1) x 232 MiB", "repin"),
]


def main() -> int:
    ok = []
    base = SCR / "clean"
    mirror(base)
    rc, out = run(base, "tools/seal_v24.py")
    got = [ln.split()[0] for ln in out[-3:]]
    good = rc == 0 and got == WANT
    ok.append(good)
    print(f"{'OK  ' if good else 'FAIL'} C0 the unmodified mirror seals with the real packet's md5s {got}  [{(out[-4] if len(out) > 3 else out)}]"[:600])
    (base / P / "box/verdicts.py").chmod(0o600)
    rc, out = run(base, "tools/seal_v24.py")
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
        if old is None:
            shutil.copyfile(root / P / new, p)
        else:
            edit(p, old, new)
        if kind == "repin":
            run(root, "tools/repin_v24.py", "--write")
            run(root, "tools/seal_v24.py", "--write-diff")
        rc, out = run(root, "tools/seal_v24.py")
        refused = rc != 0 and any(ln.startswith("REFUSED:") for ln in out)
        ok.append(refused)
        print(f"{'OK  ' if refused else 'FAIL'} {name}: {'REFUSED' if refused else 'NOT refused'}  [{(out[-1] if out else '')[:200]}]")
        if kind == "regen":
            run(root, "tools/seal_v24.py", "--write-diff")
            rc, out = run(root, "tools/seal_v24.py")
            sem = rc != 0 and any(ln.startswith("REFUSED:") and "v23_to_v24.diff" not in ln for ln in out)
            ok.append(sem)
            print(f"{'OK  ' if sem else 'FAIL'} {name.split()[0]}b the same with the diff regenerated: "
                  f"{'REFUSED' if sem else 'NOT refused'}  [{(out[-1] if out else '')[:200]}]")
        shutil.rmtree(root)
    print(f"SEAL_NEGATIVE_CONTROL {sum(ok)}/{len(ok)} OK")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
