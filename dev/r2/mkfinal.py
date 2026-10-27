"""Build the frozen candidate from a check log's final '[table+]' line.
usage: python mkfinal.py <log> <out.py>
Every lsk / tma / sk entry goes to LSK_TABLE / TMA_TABLE / SK_TABLE; skinny / cuBLAS entries must already be what the base
table (TUNED_V2 + TUNED_WS + table_a) produces -- any difference is printed and goes into a TUNED_V2/TUNED_WS override."""
import os
import subprocess
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from parse_table import parse_line  # noqa: E402

log, out = sys.argv[1], sys.argv[2]
line = [l for l in open(log) if l.startswith("[table+]")][-1]
t = parse_line(line)
base_line = [l for l in open(log) if l.startswith("[table]")][-1]
base = parse_line(base_line)
lsk, tma, sk, over = {}, {}, {}, {}
for k, c in sorted(t.items()):
    if c[0] == "lsk":
        lsk[k] = c
    elif c[0] == "tma":
        tma[k] = c
    elif c[0] == "sk":
        sk[k] = c
    elif base.get(k) != c:
        over[k] = c
        print("override (base table differs):", k, base.get(k), "->", c)


def fmt(d):
    return "{\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in sorted(d.items())) + "}"


src = f'''# ================================================================ r2 FROZEN table (from {log.rsplit("/", 1)[-1]})
FIN_TUNE = False
LSK_TABLE = {fmt(lsk)}
TMA_TABLE = {fmt(tma)}
SK_TABLE = {fmt(sk)}
'''
if over:
    src += f"TUNED_WS.update({{k: [v] for k, v in {fmt(over)}.items()}})\n"
open("/tmp/r2_final_tables.py", "w").write(src)
py = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python"
subprocess.check_call([py, "build.py", os.environ.get("R2_BASE", "base_lean.py"), out, "--nolab", "--extra", "table_a.py", "lsk2.py", "lsk_sweep2.py",
                       "fold.py", "sk.py", "tma2.py"] + [e for e in os.environ.get("R2_EXTRA", "").split(",") if e]
                      + ["fin.py", "fork_fix.py", "/tmp/r2_final_tables.py"],
                      cwd=__file__.rsplit("/", 1)[0])
s = open(out).read()
s = s.replace("\nLSK_TUNE = True  # narrow sweep", "\nLSK_TUNE = False  # narrow sweep", 1).replace("\nSK_TUNE = True\n", "\nSK_TUNE = False\n", 1)
open(out, "w").write(s)
print(src)
