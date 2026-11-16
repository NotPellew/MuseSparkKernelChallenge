#!/usr/bin/env python3
"""Negative control for tools/seal_v29.py (outside the seal; tests/out). In a scratch MIRROR of the needed repo paths (the
real packets are never touched), the unmodified mirror must seal with the same three md5s as the real packet, and every
mutant must be REFUSED. Each mutant gets a fresh mirror. For mutants of re-pinned or unchanged files the recorded diff is
then regenerated and the seal must STILL refuse (its semantic checks alone); hand-changed and added files are held by the
recorded diff (and their meaning by the runner's suites), so for them the plain refusal is what is tested.
  SGL_REPO=<repo with 297e54fd> python3 -I -B seal_nc_v29.py <repo root> <empty scratch dir> <PREREG md5> <PINS md5> <MD5SUMS md5>
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO, SCR = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
WANT = sys.argv[3:6]
P = "serving/m0e_20261116_v29"
NEED = (["serving/m0e_20261105"] + [f"serving/m0e_20261105_v{i}" for i in range(2, 13)]
        + [f"serving/m0e_20261109_v{i}" for i in range(13, 17)]
        + ["serving/m0e_20261110_v17", "serving/m0e_20261110_v18", "serving/m0e_20261110_v19", "serving/m0e_20261110_v20",
           "serving/m0e_20261110_v21", "serving/m0e_20261110_v22", "serving/m0e_20261111_v23", "serving/m0e_20261113_v24",
           "serving/m0e_20261113_v25", "serving/m0e_20261114_v26", "serving/m0e_20261114_v27", "serving/m0e_20261116_v28", P,
           "dev/research/timing_table/tools", "serving/m0e_v2_20261111", "serving/m0e_v2b_20261111", "serving/m0e_v2c_20261111",
           "serving/m0e_v2d_20261113", "serving/m0e_v2e_20261114", "serving/m0e_v2f_20261115", "serving/m0e_rebase_297e54fd_20261110",
           "serving/m0_20261104_realprobe", "serving/m0_20261104_gate", "serving/tools/tiny_muse", "serving/tools/tiny_muse_297e54fd",
           "serving/m0e_reshape_20261109_v2", "serving/m0e_reshape_20261109_v3", "serving/m0e_reshape_20261109_v4",
           "serving/release_m0d_20261104", "serving/m0e_20261112_ev4", "problems/moe_w4a16/pubbase_20261102/keell",
           "h200/results/gate_20261104T190317Z/raw_results/03_measure/run/items",
           "h200/results/m0e_20261116T090449Z/raw_results/50_v2e",    # v29: v28's run records (ff_v28_noop_plant, proof deps)
           "problems/prefill_layer/tests"])                             # v29: v2f's cross-compile helper (proof deps)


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
# "plain" = a hand-changed or added file, the diff itself, or a file outside the packet; "repin" = edit, then repin --write
# and the diff regenerated (the seal's semantic checks alone must refuse)
MUTANTS = [
    ("M1 H4's NO EFFECT outcome removed from plant_rule (box/v2e_score.py, a hand-changed file)", "box/v2e_score.py",
     '    if p["changed"] < PLANT_MIN or p["calls"] < 1 or p[clean_key]["bits_equal"] or p[clean_key]["num"] == 0:', "    if False:", "plain"),
    ("M2 the runner's ff_v28_noop_plant control removed (re-pinned)", "tools/run_tests_v29.sh",
     "control ff_v28_noop_plant ", "# control ff_v28_noop_plant ", "regen"),
    ("M3 the launcher's EXT_JIT_FAST changed (diff regenerated: the seal's caps check)", "box/run_m0e.sh", "EXT_JIT_FAST=300 ", "EXT_JIT_FAST=120 ", "repin"),
    ("M4 the shared Triton cache removed from the extension's stages (a hand-changed file)", "box/run_m0e.sh",
     "TRITON_CACHE_DIR=/tmp/v2e_triton timeout", "timeout", "plain"),
    ("M5 the launcher's first timing order not the scorer's (diff regenerated: the seal's BLOCKS check)", "box/run_m0e.sh",
     'EXT_BLOCKS="b1:L,G,H,G2,D ', 'EXT_BLOCKS="b1:G,L,H,G2,D ', "repin"),
    ("M6 patch.diff gains a byte", "patch.diff", None, None, "regen"),
    ("M7 stage 3's window widened in the stop plan (v28's bytes)", "box/operator/stop_plan.py", "S3_WINDOW = 1500", "S3_WINDOW = 2000", "regen"),
    ("M8 SESSION_DIFF.md's section 28 edited (only the title and section 29 may change)", "box/operator/SESSION_DIFF.md",
     "- **No session code change.** Every operator file is v27's bytes", "- **No session code change (edited).** Every operator file is v27's bytes", "regen"),
    ("M9 the recorded diff edited", "tools/v28_to_v29.diff", "# CHANGED box/v2e_score.py", "# CHANGED box/v2e_score.py (edited)", "plain"),
    ("M10 the cap raised in the PREREG template (re-pinned, diff regenerated)", "tools/prereg_v29_section0.md",
     "**Cap: 60 GPU-min**", "**Cap: 90 GPU-min**", "repin"),
    ("M11 the cap-50 replacement removed from the PREREG template (re-pinned, diff regenerated)", "tools/prereg_v29_section0.md",
     "**Fable's cap 50 (v2f's DECISION_fable.md 4) is replaced by 60**", "Fable's cap 50 is noted", "repin"),
    ("M12 PREREG names another EXT_JIT_FAST than the launcher (re-pinned, diff regenerated)", "tools/prereg_v29_section0.md",
     "`EXT_JIT_FAST=300`", "`EXT_JIT_FAST=600`", "repin"),
    ("M13 eaeb7407 planted in box/v2e_probe.py (a hand-changed file; diff regenerated)", "box/v2e_probe.py",
     "SEED = 20261114\n", "SEED = 20261114\nOLD = \"eaeb74070b41fcbaa84061d684799290\"\n", "repin"),
    ("M14 an extension item swapped in items_ext.json (a hand-changed file)", "manifest/items_ext.json", '"tag": "L38.r1"', '"tag": "L38.r2"', "plain"),
    ("M15 the stage 3 probe (v28's bytes) changed", "box/m0e_probe.py", "EXPERT_P, ROW_P = 5, 7", "EXPERT_P, ROW_P = 5, 8", "regen"),
    ("M16 v28's sealed MD5SUMS edited (in the mirror)", "../m0e_20261116_v28/MD5SUMS_m0e", None, None, "plain"),
    ("M17 M1's S bound raised (box/v2e_score.py; diff regenerated: the seal's M1 check)", "box/v2e_score.py",
     'M1_BOUND = {"S": 900_000_000,', 'M1_BOUND = {"S": 950_000_000,', "repin"),
    ("M18 the v2f packet's patch changed (in the mirror: the re-pin refuses it against that packet's MD5SUMS)",
     "../m0e_v2f_20261115/patch.diff", None, None, "plain"),
    ("M19 a v28 run record changed (in the mirror: the proof dependencies no longer match)",
     "../../h200/results/m0e_20261116T090449Z/raw_results/50_v2e/num/run/stage_num.json", None, None, "plain"),
    ("M20 v2f's threshold changed in the scorer (a hand-changed file)", "box/v2e_score.py", "HOT_MIN = 2048", "HOT_MIN = 1024", "plain"),
]


def main() -> int:
    ok = []
    base = SCR / "clean"
    mirror(base)
    rc, out = run(base, "tools/seal_v29.py")
    got = [ln.split()[0] for ln in out[-3:]]
    good = rc == 0 and got == WANT
    ok.append(good)
    print(f"{'OK  ' if good else 'FAIL'} C0 the unmodified mirror seals with the real packet's md5s {got}  [{(out[-4] if len(out) > 3 else out)}]"[:600])
    (base / P / "box/verdicts.py").chmod(0o600)
    rc, out = run(base, "tools/seal_v29.py")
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
            p.write_bytes(p.read_bytes() + b"\n")
        else:
            edit(p, old, new)
        if kind == "repin":
            run(root, "tools/repin_v29.py", "--write")
            run(root, "tools/seal_v29.py", "--write-diff")
        rc, out = run(root, "tools/seal_v29.py")
        refused = rc != 0 and any(ln.startswith("REFUSED:") for ln in out)
        ok.append(refused)
        print(f"{'OK  ' if refused else 'FAIL'} {name}: {'REFUSED' if refused else 'NOT refused'}  [{(out[-1] if out else '')[:200]}]")
        if kind == "regen":
            run(root, "tools/seal_v29.py", "--write-diff")
            rc, out = run(root, "tools/seal_v29.py")
            sem = rc != 0 and any(ln.startswith("REFUSED:") and "v28_to_v29.diff" not in ln for ln in out)
            ok.append(sem)
            print(f"{'OK  ' if sem else 'FAIL'} {name.split()[0]}b the same with the diff regenerated: "
                  f"{'REFUSED' if sem else 'NOT refused'}  [{(out[-1] if out else '')[:200]}]")
        shutil.rmtree(root)
    print(f"SEAL_NEGATIVE_CONTROL {sum(ok)}/{len(ok)} OK")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
