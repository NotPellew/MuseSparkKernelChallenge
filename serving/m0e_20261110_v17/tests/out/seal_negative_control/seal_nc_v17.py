#!/usr/bin/env python3
"""Negative control for tools/seal_v17.py (outside the seal; tests/out). In a scratch MIRROR of the needed repo paths (the
real packets are never touched), the unmodified mirror must seal with the same three md5s as the real packet, and every
mutant must be REFUSED. Each mutant gets a fresh copy of the v17 packet in the mirror.
  SGL_REPO=<repo with 297e54fd> python3 -I -B seal_nc_v17.py <repo root> <empty scratch dir> <PREREG md5> <PINS md5> <MD5SUMS md5>
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO, SCR = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
WANT = sys.argv[3:6]
P = "serving/m0e_20261110_v17"
NEED = (["serving/m0e_20261105"] + [f"serving/m0e_20261105_v{i}" for i in range(2, 13)]
        + [f"serving/m0e_20261109_v{i}" for i in range(13, 17)]
        + ["serving/m0e_20261110_v17", "serving/m0e_rebase_297e54fd_20261110", "serving/m0_20261104_realprobe",
           "serving/m0_20261104_gate", "serving/tools/tiny_muse", "serving/tools/tiny_muse_297e54fd"])


def mirror(root: Path):
    for n in NEED:
        shutil.copytree(REPO / n, root / n, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))


def seal(root: Path):
    r = subprocess.run([sys.executable, "-I", "-B", str(root / P / "tools/seal_v17.py")], capture_output=True, text=True, timeout=600)
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()


def edit(path: Path, old: str, new: str):
    s = path.read_text()
    assert s.count(old) >= 1, (path, old)
    path.write_text(s.replace(old, new, 1))


MUTANTS = [
    ("M1 stage2b_score.py HEALTH_MAX_S 1000 (a widened bound)", "box/stage2b_score.py", "= 900.0, 60.0, 60.0, 90.0", "= 1000.0, 60.0, 60.0, 90.0"),
    ("M2 run_m0e.sh stage 3 window 960 -> 999", "box/run_m0e.sh", "H3=$(( T3S + 960 ))", "H3=$(( T3S + 999 ))"),
    ("M3 m0e_score.py back to v16's patch md5", "box/m0e_score.py", '"79ee7d9d931d8658f699fa49fed5a5e9"', '"8c74d628c594bf6cc44854312005b360"'),
    ("M4 flow.sh (declared SAME) gains a comment", "box/flow.sh", "flow_main() {", "flow_main() {  # x"),
    ("M5 the realprobe copy changes a fourth line", "box/realprobe_297e54fd.py", "JUDGE_WIDTHS = (8,", "JUDGE_WIDTHS = (8, 9,"),
    ("M6 stop_plan.py FUSE_AT +1 s", "box/operator/stop_plan.py", "FUSE_AT = BOX_HARD_END + 270", "FUSE_AT = BOX_HARD_END + 271"),
    ("M7 the recorded diff edited", "tools/v16_to_v17.diff", "+S2B_HEALTH=900", "+S2B_HEALTH=901"),
    ("M8 remote_preflight.sh names the old tag again", "box/operator/remote_preflight.sh", "|| echo IMAGE_ABSENT_THE_LAUNCHER_PULLS_IT",
     "|| docker image inspect lmsysorg/sglang:dev-muse-spark-open"),
    ("M9 stage2b_score.py TOOLS pins v16's make_tiny", "box/stage2b_score.py", '"f1b882799ca7582aae2b4dcfefddbe0d"', '"a7bb80bd4f40d614bdb6f389384008be"'),
    ("M10 base_297e54fd.md5 loses one line", "manifest/base_297e54fd.md5", None, None),
]


def main() -> int:
    ok = []
    base = SCR / "clean"
    mirror(base)
    rc, out = seal(base)
    got = [ln.split()[0] for ln in out[-3:]]
    good = rc == 0 and got == WANT
    ok.append(good)
    print(f"{'OK  ' if good else 'FAIL'} C0 the unmodified mirror seals with the real packet's md5s {got}")
    for i, (name, f, old, new) in enumerate(MUTANTS):
        root = SCR / f"m{i}"
        mirror(root)
        p = root / P / f
        if old is None:
            lines = p.read_text().splitlines(keepends=True)
            p.write_text("".join(lines[:100] + lines[101:]))
        else:
            edit(p, old, new)
        rc, out = seal(root)
        refused = rc != 0 and any(ln.startswith("REFUSED:") for ln in out)
        ok.append(refused)
        print(f"{'OK  ' if refused else 'FAIL'} {name}: {'REFUSED' if refused else 'NOT refused'}  [{(out[-1] if out else '')[:160]}]")
        if not name.startswith(("M4 ", "M7 ")):
            # the same mutant with the recorded diff regenerated: the semantic checks alone must refuse it
            subprocess.run([sys.executable, "-I", "-B", str(root / P / "tools/seal_v17.py"), "--write-diff"], capture_output=True, timeout=600)
            rc, out = seal(root)
            sem = rc != 0 and any(ln.startswith("REFUSED:") and "v16_to_v17.diff" not in ln for ln in out)
            ok.append(sem)
            print(f"{'OK  ' if sem else 'FAIL'} {name.split()[0]}b the same with the diff regenerated: "
                  f"{'REFUSED' if sem else 'NOT refused'}  [{(out[-1] if out else '')[:160]}]")
        shutil.rmtree(root)
    print(f"SEAL_NEGATIVE_CONTROL {sum(ok)}/{len(ok)} OK")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
