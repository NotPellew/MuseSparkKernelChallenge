"""Freeze an r9 candidate from a sweep log: [r9-table] -> lzk entries (LZK_TABLE, via mkfrozen.py, lean) + lzx entries
(LZX_TABLE, via mk_r9.py --int r9_int_final.py). Entries the sweep did not adopt keep the r3f1 (board-lead) choice.
usage: python3 dev/r9/mkfinal_r9.py <out.py> <sweep.log> [--drop layer:m,...] [--note ...]"""
import argparse
import ast
import os
import subprocess  # noqa: S404  (local build tool only; never part of a submission)
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("log")
ap.add_argument("--drop", default="")
ap.add_argument("--note", default="")
a = ap.parse_args()
line = next(l for l in open(a.log) if l.startswith("[r9-table] "))
table = ast.literal_eval(line[len("[r9-table] "):].strip())
for d in filter(None, a.drop.split(",")):
    l, m = d.split(":")
    table.pop((l, int(m)), None)
lzk = {k: v for k, v in table.items() if v[0] == "lzk"}
lzx = {k: v for k, v in table.items() if v[0] == "lzx"}
base = os.path.join(HERE, "_base_" + os.path.basename(a.out))
subprocess.check_call([sys.executable, os.path.join(HERE, "mkfrozen.py"), base, repr(lzk), "--core", "lzk_core_final.py",
                       "--int", "lzk_int_final.py", "--lean", "--note", a.note or "r9 lzk entries"])
subprocess.check_call([sys.executable, os.path.join(HERE, "mk_r9.py"), a.out, "--base", os.path.basename(base),
                       "--int", "r9_int_final.py", "--lzx-table", repr(lzx), "--note", a.note or "r9 lzx entries"])
os.remove(base)
print(f"lzk {len(lzk)} entries, lzx {len(lzx)} entries")
