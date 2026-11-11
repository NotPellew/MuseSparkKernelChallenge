#!/usr/bin/env python3
"""Negative control for tools/seal_v23.py (outside the seal; tests/out). In a scratch MIRROR of the needed repo paths (the
real packets are never touched), the unmodified mirror must seal with the same three md5s as the real packet, and every
mutant must be REFUSED. Each mutant gets a fresh mirror.
  SGL_REPO=<repo with 297e54fd> python3 -I -B seal_nc_v23.py <repo root> <empty scratch dir> <PREREG md5> <PINS md5> <MD5SUMS md5>
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO, SCR = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
WANT = sys.argv[3:6]
P = "serving/m0e_20261111_v23"
NEED = (["serving/m0e_20261105"] + [f"serving/m0e_20261105_v{i}" for i in range(2, 13)]
        + [f"serving/m0e_20261109_v{i}" for i in range(13, 17)]
        + ["serving/m0e_20261110_v17", "serving/m0e_20261110_v18", "serving/m0e_20261110_v19", "serving/m0e_20261110_v20", "serving/m0e_20261110_v21", "serving/m0e_20261110_v22", "serving/m0e_20261111_v23", "serving/m0e_v2_20261111", "serving/m0e_v2b_20261111", "serving/m0e_v2c_20261111", "serving/m0e_rebase_297e54fd_20261110", "serving/m0_20261104_realprobe",
           "serving/m0_20261104_gate", "serving/tools/tiny_muse", "serving/tools/tiny_muse_297e54fd",
           # v23: what tools/repin_v23.py reads for manifest/proof_dependencies.md5 (the seal recomputes it)
           "serving/m0e_reshape_20261109_v2", "serving/m0e_reshape_20261109_v3", "serving/m0e_reshape_20261109_v4",
           "serving/release_m0d_20261104", "problems/moe_w4a16/pubbase_20261102/keell"])


def mirror(root: Path):
    for n in NEED:
        shutil.copytree(REPO / n, root / n, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))


def seal(root: Path):
    r = subprocess.run([sys.executable, "-I", "-B", str(root / P / "tools/seal_v23.py")], capture_output=True, text=True, timeout=600)
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()


def edit(path: Path, old: str, new: str):
    s = path.read_text()
    assert s.count(old) >= 1, (path, old)
    path.write_text(s.replace(old, new, 1))


MUTANTS = [
    ("M1 the stage 2b scorer's pin back to 79ee7d9d", "box/stage2b_score.py", 'PATCH_MD5 = "75f5bab8c5508f7b3e2645d2ce5fa42a"', 'PATCH_MD5 = "79ee7d9d931d8658f699fa49fed5a5e9"'),
    ("M2 the stage 3 scorer's pin back to 79ee7d9d", "box/m0e_score.py", 'EXPECTED_PATCH_MD5 = "75f5bab8c5508f7b3e2645d2ce5fa42a"', 'EXPECTED_PATCH_MD5 = "79ee7d9d931d8658f699fa49fed5a5e9"'),
    ("M3 the launcher's tree md5 of the hook back to 79ee7d9d's", "manifest/tree_m0e.md5",
     "06e97989482f8fbb807b0f4a5d05e5a5  python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py", "7c4e82a8d353e171ec2506fbf3ea8bf1  python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py"),
    ("M4 fixtures_cpu: the update fixtures no longer run", "tests/fixtures_cpu.py", "        fixtures_updates(adm, tree)  # V2 (C1)\n", ""),
    ("M5 the device proof reads item 10 from this packet again", "tests/prove_device_code.py", '    sums_v2 = md5sums(V2PKT / "MD5SUMS")', '    sums_v2 = md5sums(M0E / "MD5SUMS")'),
    ("M6 the create gate: an empty record counts as resolved (process control is v22's)", "box/run_m0e.sh",
     '  w="$(grep -a \'^CREATE_STATE=\' "$WD_STATE")" || return 1', '  w="$(grep -a \'^CREATE_STATE=\' "$WD_STATE")" || true'),
    ("M7 the runner's fixtures_cpu count back to 93", "tools/run_tests_v23.sh", "'^M0E_FIXTURES 112/112 OK'", "'^M0E_FIXTURES 93/93 OK'"),
    ("M8 a sealed test file no longer synced", "box/operator/SYNC_FILES.txt", "serving/m0e_20261111_v23/tests/test_stop_plan.py\n", ""),
    ("M9 flow.sh (declared SAME) gains a comment", "box/flow.sh", "flow_main() {", "flow_main() {  # x"),
    ("M10 the recorded diff edited", "tools/v22_to_v23.diff", '+    case("X17c v23', '+    case("X17d v23'),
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
            subprocess.run([sys.executable, "-I", "-B", str(root / P / "tools/seal_v23.py"), "--write-diff"], capture_output=True, timeout=600)
            rc, out = seal(root)
            sem = rc != 0 and any(ln.startswith("REFUSED:") and "v22_to_v23.diff" not in ln for ln in out)
            ok.append(sem)
            print(f"{'OK  ' if sem else 'FAIL'} {name.split()[0]}b the same with the diff regenerated: "
                  f"{'REFUSED' if sem else 'NOT refused'}  [{(out[-1] if out else '')[:160]}]")
        shutil.rmtree(root)
    print(f"SEAL_NEGATIVE_CONTROL {sum(ok)}/{len(ok)} OK")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
