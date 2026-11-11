#!/usr/bin/env python3
"""Negative control for tools/seal_v22.py (outside the seal; tests/out). In a scratch MIRROR of the needed repo paths (the
real packets are never touched), the unmodified mirror must seal with the same three md5s as the real packet, and every
mutant must be REFUSED. Each mutant gets a fresh mirror.
  SGL_REPO=<repo with 297e54fd> python3 -I -B seal_nc_v22.py <repo root> <empty scratch dir> <PREREG md5> <PINS md5> <MD5SUMS md5>
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO, SCR = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
WANT = sys.argv[3:6]
P = "serving/m0e_20261110_v22"
NEED = (["serving/m0e_20261105"] + [f"serving/m0e_20261105_v{i}" for i in range(2, 13)]
        + [f"serving/m0e_20261109_v{i}" for i in range(13, 17)]
        + ["serving/m0e_20261110_v17", "serving/m0e_20261110_v18", "serving/m0e_20261110_v19", "serving/m0e_20261110_v20", "serving/m0e_20261110_v21", "serving/m0e_20261110_v22", "serving/m0e_rebase_297e54fd_20261110", "serving/m0_20261104_realprobe",
           "serving/m0_20261104_gate", "serving/tools/tiny_muse", "serving/tools/tiny_muse_297e54fd"])


def mirror(root: Path):
    for n in NEED:
        shutil.copytree(REPO / n, root / n, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))


def seal(root: Path):
    r = subprocess.run([sys.executable, "-I", "-B", str(root / P / "tools/seal_v22.py")], capture_output=True, text=True, timeout=600)
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()


def edit(path: Path, old: str, new: str):
    s = path.read_text()
    assert s.count(old) >= 1, (path, old)
    path.write_text(s.replace(old, new, 1))


MUTANTS = [
    ("M1 B1: an empty record counts as resolved again", "box/run_m0e.sh",
     '  w="$(grep -a \'^CREATE_STATE=\' "$WD_STATE")" || return 1', '  w="$(grep -a \'^CREATE_STATE=\' "$WD_STATE")" || true'),
    ("M2 B1: an unreadable results record ignored", "box/run_m0e.sh",
     '  f="$(cat "$RESULTS/create_state.txt")" || return 1', '  f="$(cat "$RESULTS/create_state.txt" 2>/dev/null)" || f="none"'),
    ("M3 B1: the two records no longer compared", "box/run_m0e.sh",
     '[[ "$s1" == "$s2" && "$s1" =~ ^none\\ (pending\\ resolved\\ )*$ ]] || return 1', '[[ "$s1" =~ ^none\\ (pending\\ resolved\\ )*$ ]] || return 1'),
    ("M4 B1: the launcher's own copy not compared", "box/run_m0e.sh",
     '  [[ "${1:-}" != launcher || "$s1" == "${CREATE_SEQ:-}" ]] || return 1\n', ''),
    ("M5 B1: the watchdog's 'no start yet' record dropped", "box/run_m0e.sh",
     'echo "CREATE_STATE=none" >> "$WD_STATE"; CREATE_SEQ="none "', 'CREATE_SEQ="none "'),
    ("M6 B1: the receipt's container no longer checked against the last start", "box/run_m0e.sh",
     '  [[ "$last" == none\\ * || "${last##* }" == "${CNAME:-}" ]] || return 1\n', ''),
    ("M7 sync: the whole packet (tests/out included) synced again", "box/operator/SYNC_FILES.txt",
     "serving/m0e_20261110_v22/PREREG_m0e.md\n", "serving/m0e_20261110_v22/\nserving/m0e_20261110_v22/PREREG_m0e.md\n"),
    ("M8 sync: a sealed test file no longer synced", "box/operator/SYNC_FILES.txt",
     "serving/m0e_20261110_v22/tests/test_stop_plan.py\n", ""),
    ("M9 flow.sh (declared SAME) gains a comment", "box/flow.sh", "flow_main() {", "flow_main() {  # x"),
    ("M10 the recorded diff edited", "tools/v21_to_v22.diff", "+create_resolved() {", "+create_resolved()  {"),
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
        if not name.startswith(("M9 ", "M10 ")):
            # the same mutant with the recorded diff regenerated: the semantic checks alone must refuse it
            subprocess.run([sys.executable, "-I", "-B", str(root / P / "tools/seal_v22.py"), "--write-diff"], capture_output=True, timeout=600)
            rc, out = seal(root)
            sem = rc != 0 and any(ln.startswith("REFUSED:") and "v21_to_v22.diff" not in ln for ln in out)
            ok.append(sem)
            print(f"{'OK  ' if sem else 'FAIL'} {name.split()[0]}b the same with the diff regenerated: "
                  f"{'REFUSED' if sem else 'NOT refused'}  [{(out[-1] if out else '')[:160]}]")
        shutil.rmtree(root)
    print(f"SEAL_NEGATIVE_CONTROL {sum(ok)}/{len(ok)} OK")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
