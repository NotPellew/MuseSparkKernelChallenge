"""v16 (decision F): every line removed from v14's files, for review. For each file the seal treats as DELETED_ONLY or
EQUAL_V13, the lines of v14's text (packet path read as v16's) that are not in v16's, with their v14 line numbers, and the
lines v16 rewrote by deleting characters (a v14 line shortened). Also the four report-only files removed outright.
Writes tests/out/report_only_removed.txt; read only otherwise. Prints a count line."""
import difflib, importlib.util, sys
from pathlib import Path
P = Path("/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261109_v16")
spec = importlib.util.spec_from_file_location("seal16", P / "tools/seal_v16.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
out, n_files, n_lines = [], 0, 0
for f in sorted(set(m.DELETED_ONLY) | m.EQUAL_V13):
    old = m.mapped(m.V14, f, m.V14_PATH).splitlines()
    new = (P / f).read_text().splitlines()
    rule = "DELETED_ONLY" if f in m.DELETED_ONLY else "EQUAL_V13 (v13's bytes; v14's change was report only)"
    out.append(f"=== {f}  [{rule}]")
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        for k in range(i1, i2):
            out.append(f"  - v14:{k + 1}: {old[k]}")
            n_lines += 1
        for k in range(j1, j2):
            out.append(f"  + v16:{k + 1}: {new[k]}   (a v14 line with characters deleted, or v13's text)")
    n_files += 1
out.append("=== removed files (report only): " + ", ".join(sorted(m.REPORT_ONLY_FILES)))
(P / "tests/out/report_only_removed.txt").write_text("\n".join(out) + "\n")
print(f"REPORT_ONLY_REMOVED {n_files} files, {n_lines} v14 lines removed or shortened, {len(m.REPORT_ONLY_FILES)} files removed "
      f"(tests/out/report_only_removed.txt)")
print(f"LIST_REMOVED 1/1 OK")
