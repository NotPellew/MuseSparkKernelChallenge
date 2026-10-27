"""Summarize an r9 lab log: per shape the board time, best WV9 per (split, config) and FINAL/FINAL2 lines.
usage: python r9/parse_lab.py <log>"""
import re
import sys

for line in open(sys.argv[1], errors="ignore"):
    line = line.rstrip()
    if not line.startswith("LAB r9"):
        continue
    if re.match(r"LAB r9 (f|s)[Bd]\d+ L\d", line):
        head, rest = line.split(" | ", 1)
        items = rest.split(" ")
        rows = []
        for it in items:
            m = re.match(r"([\d.]+):(\S+)\(err=([^)]*)\)", it)
            if m:
                rows.append((float(m.group(1)), m.group(2), m.group(3)))
        board = [r for r in rows if r[1].startswith("board")]
        wv = sorted([r for r in rows if not r[1].startswith("board")])
        print(head)
        for r in board + wv:
            print(f"   {r[0]:8.2f}  {r[1]:45s} err {r[2]}")
    else:
        print(line[:400])
