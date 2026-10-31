#!/usr/bin/env python3
"""Rebuild the window-B ft1 tables (build_table, unchanged code, same configs as tools/run_all.py) and the final tables (tools/finalize.py,
unchanged code, redirected to final_v2/) after the tt/roles.py d32 pooler/unpooler fix.  Never writes to final/ or out_final/.

usage (repo root):  python3 dev/research/windowB_results_2026-10-31/final_v2/tools/rebuild_v2.py [--old-roles]
  default      -> staging /tmp/final_v2_stage/new_final/, then the files are copied to final_v2/  (fixed roles.py)
  --old-roles  -> staging /tmp/final_v2_stage/ctl_final/ only  (CONTROL: the pre-fix d32 labels re-applied in-process;
                  must reproduce final/ byte for byte, proving this rebuild path is faithful)"""
import os, sys, shutil, runpy
from pathlib import Path
ROOT = Path(__file__).resolve().parents[5]
R0 = ROOT / "dev/research/windowB_results_2026-10-31"
OLD = "--old-roles" in sys.argv
STAGE = Path("/tmp/final_v2_stage")      # finalize.py's manifest() globs its whole output dir: build outside final_v2/, copy the files in afterwards
WORK = STAGE / ("work_ctl" if OLD else "work_new")
FINAL = STAGE / ("ctl_final" if OLD else "new_final")
sys.path.insert(0, str(ROOT / "dev/research/timing_table"))
if OLD:
    from tt import roles
    roles.SK2_ROLE[(2, 32, 4, 2, 2, 2, 3)] = "pooler"
    roles.SK2_ROLE[(2, 32, 2, 2, 2, 2, 5)] = "unpooler"

# ---- work dir: the inputs finalize.py reads from R, out_final rebuilt for windowB_ft1, copied for windowB (ft2 bf16 / prefill: no sk2 kernel, mark_p4-processed)
if WORK.exists():
    shutil.rmtree(WORK)
(WORK / "out_final").mkdir(parents=True)
for f in ("gates.json", "gates_implied_basis.json", "floors_pass_split.json", "floors_compare.md", "floors_pass_split.txt"):
    shutil.copy(R0 / f, WORK / f)
shutil.copytree(R0 / "out_final/windowB", WORK / "out_final/windowB")
shutil.copy(R0 / "out_final/prefill_dropped_share_rows.csv", WORK / "out_final/prefill_dropped_share_rows.csv")
os.symlink(R0 / "configs", WORK / "configs")

# ---- build_table on the four ft1 configs: tools/run_all.py's own source with R pointed at the work dir (configs symlinked, outputs separate)
src = (R0 / "tools/run_all.py").read_text()
old_line = 'R = ROOT / "dev/research/windowB_results_2026-10-31"'
assert src.count(old_line) == 1
src = src.replace(old_line, f"R = Path({str(WORK)!r})")
root_line = "ROOT = Path(__file__).resolve().parents[4]"
assert src.count(root_line) == 1
src = src.replace(root_line, f"ROOT = Path({str(ROOT)!r})")
src = src.replace('for sub in ("windowB", "windowB_ft1"):', 'for sub in ("windowB_ft1",):')
assert 'for sub in ("windowB_ft1",):' in src
assert src.count("out=str(out.relative_to(ROOT))") == 1
src = src.replace("out=str(out.relative_to(ROOT))", "out=str(out)")      # work dir lies outside the repo: only the summary record changes
g = {"__file__": str(WORK / "tools_run_all.py"), "__name__": "__run_all__"}
exec(compile(src, "run_all(patched)", "exec"), g)
bad = [r for r in g["summary"] if r["status"] != "OK"]
assert not bad, bad

# ---- finalize.py (unchanged), redirected
sys.path.insert(0, str(R0 / "tools"))
import finalize as F
if FINAL.exists():
    shutil.rmtree(FINAL)
FINAL.mkdir(parents=True)
F.R = WORK
F.FINAL = FINAL
F.main()
print("final tables written to", FINAL)

if not OLD:
    for f in FINAL.glob("*"):
        shutil.copy(f, R0 / "final_v2" / f.name)
    print("copied", len(list(FINAL.glob('*'))), "files to final_v2/")
else:
    import filecmp
    d = filecmp.dircmp(R0 / "final", FINAL)
    ctl = f"CONTROL (old d32 labels re-applied in-process): files compared {len(d.common)}, differing {sorted(d.diff_files)}, only-in-final {sorted(d.left_only)}, only-in-control {sorted(d.right_only)}"
    print(ctl)
    (R0 / "final_v2" / "CONTROL_RESULT.txt").write_text(ctl + "\n")
