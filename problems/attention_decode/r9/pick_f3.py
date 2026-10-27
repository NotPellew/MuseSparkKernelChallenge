"""From an r9 lab log, list per shape the FINAL / FINAL2 rows and the best WV9 config vs the board (both seeds).
usage: python r9/pick_f3.py <log> [rule_pct=3]"""
import re
import sys

rule = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
fin = {}
for line in open(sys.argv[1], errors="ignore"):
    m = re.match(r"LAB r9 (FINAL2?) (\S+) \| (.*?) \| best", line)
    if not m:
        continue
    kind, tag, rest = m.groups()
    rows = dict(re.findall(r"(\S+?)=([\d.]+)", rest))
    fin.setdefault(tag, {})[kind] = {k: float(v) for k, v in rows.items()}
for tag, d in fin.items():
    f1, f2 = d.get("FINAL", {}), d.get("FINAL2", {})
    b1 = [v for k, v in f1.items() if k.startswith("board")]
    b2 = [v for k, v in f2.items() if k.startswith("board")]
    print(f"{tag}: board {b1[0] if b1 else '?'} / {b2[0] if b2 else '?'}")
    for k in f1:
        if k.startswith("board"):
            continue
        g1 = 100 * (f1[k] / b1[0] - 1) if b1 else float("nan")
        g2 = 100 * (f2[k] / b2[0] - 1) if (b2 and k in f2) else float("nan")
        ok = g1 <= -rule and g2 <= -rule
        print(f"   {k:55s} {f1[k]:8.2f} ({g1:+.1f}%)  {f2.get(k, float('nan')):8.2f} ({g2:+.1f}%)  {'WIN' if ok else ''}")
