#!/usr/bin/env python3
"""Negative control for tools/seal_v19.py (outside the seal; tests/out). In a scratch MIRROR of the needed repo paths (the
real packets are never touched), the unmodified mirror must seal with the same three md5s as the real packet, and every
mutant must be REFUSED. Each mutant gets a fresh mirror.
  SGL_REPO=<repo with 297e54fd> python3 -I -B seal_nc_v19.py <repo root> <empty scratch dir> <PREREG md5> <PINS md5> <MD5SUMS md5>
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO, SCR = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
WANT = sys.argv[3:6]
P = "serving/m0e_20261110_v19"
NEED = (["serving/m0e_20261105"] + [f"serving/m0e_20261105_v{i}" for i in range(2, 13)]
        + [f"serving/m0e_20261109_v{i}" for i in range(13, 17)]
        + ["serving/m0e_20261110_v17", "serving/m0e_20261110_v18", "serving/m0e_20261110_v19", "serving/m0e_rebase_297e54fd_20261110", "serving/m0_20261104_realprobe",
           "serving/m0_20261104_gate", "serving/tools/tiny_muse", "serving/tools/tiny_muse_297e54fd"])


def mirror(root: Path):
    for n in NEED:
        shutil.copytree(REPO / n, root / n, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))


def seal(root: Path):
    r = subprocess.run([sys.executable, "-I", "-B", str(root / P / "tools/seal_v19.py")], capture_output=True, text=True, timeout=600)
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()


def edit(path: Path, old: str, new: str):
    s = path.read_text()
    assert s.count(old) >= 1, (path, old)
    path.write_text(s.replace(old, new, 1))


MUTANTS = [
    ("M1 B1: the write test back to a separate helper name", "box/run_m0e.sh",
     'run_helper "$C2B" "$IMG_WRITE"', 'run_helper "m0e2aw_$$" "$IMG_WRITE"'),
    ("M2 B1: the tree copy back to an unnamed --rm container", "box/run_m0e.sh",
     'run_helper "$C2B" "$IMG_TREE" "$D0/tree_copy.log" -v "$TREE:$TREE" -- \\',
     'bounded "$IMG_TREE" "${DOCKER[@]}" run --rm --pull=never --network none -v "$TREE:$TREE" "$IMAGE" \\'),
    ("M3 B1: cleanup no longer requires the stage 2b name absent", "box/run_m0e.sh",
     ' && [[ "$(cat "$RESULTS/02b_tiny/container_final.txt")" == absent ]]; then CLEANUP_VERIFIED=1', '; then CLEANUP_VERIFIED=1'),
    ("M4 B1: the session's inspection drops container_2b", "box/operator/session.py", "for k in sorted({n,n2})", "for k in sorted({n})"),
    ("M5 B1: helper_gone no longer asks the daemon", "box/run_m0e.sh", '&& [[ -z "$out" ]] && return 0', '&& return 0'),
    ("M6 B2: v18's uncanonicalized path back", "box/operator/remote_preflight.sh",
     ' p=$(readlink -e "${fpath[$i]}" 2>/dev/null) || p=$(sudo -n readlink -e "${fpath[$i]}")', ' p="${fpath[$i]}"'),
    ("M7 B2: the sudo fallback with readlink -f (a missing path accepted)", "box/operator/remote_preflight.sh",
     'p=$(sudo -n readlink -e', 'p=$(sudo -n readlink -f'),
    ("M8 the stage 3 window 960 -> 999", "box/run_m0e.sh", "H3=$(( T3S + 960 ))", "H3=$(( T3S + 999 ))"),
    ("M9 flow.sh (declared SAME) gains a comment", "box/flow.sh", "flow_main() {", "flow_main() {  # x"),
    ("M10 the recorded diff edited", "tools/v18_to_v19.diff", "+run_helper \"$C2B\" \"$IMG_WRITE\"", "+run_helper  \"$C2B\" \"$IMG_WRITE\""),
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
            subprocess.run([sys.executable, "-I", "-B", str(root / P / "tools/seal_v19.py"), "--write-diff"], capture_output=True, timeout=600)
            rc, out = seal(root)
            sem = rc != 0 and any(ln.startswith("REFUSED:") and "v18_to_v19.diff" not in ln for ln in out)
            ok.append(sem)
            print(f"{'OK  ' if sem else 'FAIL'} {name.split()[0]}b the same with the diff regenerated: "
                  f"{'REFUSED' if sem else 'NOT refused'}  [{(out[-1] if out else '')[:160]}]")
        shutil.rmtree(root)
    print(f"SEAL_NEGATIVE_CONTROL {sum(ok)}/{len(ok)} OK")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
