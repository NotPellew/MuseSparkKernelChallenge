"""Scenario table from the budget_sim_o9j.py logs in o9/o9j_sim/ (markdown).
usage: python o9j_table.py [o9/o9j_sim]"""
import glob
import json
import os
import re
import sys

d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "o9j_sim")
rows = []
for p in sorted(glob.glob(os.path.join(d, "*.log"))):
    txt = open(p).read()
    m = re.search(r"^SIM_RESULT (.*)$", txt, re.M)
    if not m:
        rows.append((os.path.basename(p), None, txt))
        continue
    r = json.loads(m.group(1))
    lt_line = re.search(r"^\[budget\] lt at .*: (ADMIT|SKIP)", txt, re.M)
    lt = "no LT build" if not lt_line else ("admitted" if lt_line.group(1) == "ADMIT" else "skipped")
    if lt == "admitted" and "injected late failure of lt" in txt:
        lt = "admitted, failed late"
    cz = re.search(r"^\[budget\] cz at .*: (ADMIT|SKIP)", txt, re.M)
    a9 = sorted({f"T{b}{x.split(':')[0]}:{x.split(':')[1]}" for b, v in r["routes"].items() for x in v
                 if x[:2] in ("s:", "f:")}, key=lambda s: (int(re.match(r"T(\d+)", s).group(1)), s))
    lskc = sum(1 for v in r["routes"].values() for x in v if x.endswith(":lskc"))
    mods = [k for k in ("c1", "sl", "sl2", "wv8", "wv9") if r["modules"][k]]
    rows.append((r["tag"], r, dict(lt=lt, cz=cz.group(1) if cz else "-", a9=a9, lskc=lskc, mods=mods)))
print("| scenario | file | scale | late failures | sim prepare_s | lean | attention modules | a9 routes on | cuBLASLt | cz (lskc routes) | tests |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for tag, r, x in rows:
    if r is None:
        print(f"| {tag} | NO RESULT | | | | | | | | | |")
        continue
    print(f"| {tag} | {r['cand'].replace('cand_', '').replace('_frozen.py', '')} | {r['scale']:.2f} | "
          f"{'+'.join(r['fail']) or '-'} | **{r['sim_prepare_s']:.1f}** | {int(bool(r['lean'])) if r['lean'] is not None else 'n/a'} | "
          f"{','.join(x['mods'])} | {len(x['a9'])}/8 {' '.join(x['a9'])} | {x['lt']} | {x['cz']} ({x['lskc']}) | {r['tests']} |")
