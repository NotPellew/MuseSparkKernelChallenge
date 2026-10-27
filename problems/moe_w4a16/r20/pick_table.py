"""Pick per-bucket wsk winners from an r20 lab log (judge profiles/*.log or a run_lab.py tee) and print a table post for
r20/freeze_r20.py. A bucket takes the entry with the best FULL mean delta vs B among those whose mean AND median both
beat B by >= --min percent (default 1.0); nearby sizes that map to the same bucket (bs12 -> 16, bs64 -> 32) are shown and
flagged when the chosen entry is slower than B there.
usage: python r20/pick_table.py <lab.log> [--min 1.0] [--lab r20/cand_r20d_lab.py] > r20/table_fa_post.py"""
import os, re, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
log = sys.argv[1]
mn = float(sys.argv[sys.argv.index("--min") + 1]) if "--min" in sys.argv else 1.0
labf = sys.argv[sys.argv.index("--lab") + 1] if "--lab" in sys.argv else os.path.join(HERE, "r20", "cand_r20d_lab.py")
os.environ.setdefault("MOE_ARCH", "9.0")
import importlib.util
spec = importlib.util.spec_from_file_location("lab", labf)
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)
full = {}
for line in open(log, errors="replace"):
    mm = re.match(r"\s*bs(\d+) FULL B=([\d.]+) (.*?)( rdy=\d+)?$", line.strip())
    if not mm:
        continue
    bs, base = int(mm.group(1)), float(mm.group(2))
    ents = {}
    for t in mm.group(3).split():
        m2 = re.match(r"([A-Za-z0-9]+?)([+-][\d.]+)/([+-][\d.]+)$", t)
        if m2:
            ents[m2.group(1)] = (float(m2.group(2)), float(m2.group(3)))
    full[bs] = (base, ents)
NEAR = {16: [12], 32: [64]}
table, notes = {}, []
for b in (1, 8, 16, 32, 128, 256):
    if b not in full:
        notes.append(f"bucket {b}: not measured")
        continue
    base, ents = full[b]
    if "H" in ents:   # bucket 256: the r19 path is FC's hybrid H, so entries must beat H (deltas re-based on H)
        h = ents["H"]
        base, ents = base + h[0], {n: (d[0] - h[0], d[1] - h[1]) for n, d in ents.items() if n != "H"}
    ok = [(d[0], n) for n, d in ents.items() if n in lab.LAB_WS and d[0] <= -mn / 100 * base and d[1] <= -mn / 100 * base]
    best = min(ok) if ok else None
    line = f"bucket {b}: B={base:.1f} " + " ".join(f"{n}{d[0]:+.1f}/{d[1]:+.1f}" for n, d in sorted(ents.items(), key=lambda x: x[1][0]))
    if best is None:
        notes.append(line + " -> keep r19 (no entry >= {:.1f}% in mean and median)".format(mn))
        continue
    name = best[1]
    table[b] = lab.LAB_WS[name]
    note = line + f" -> {name} ({100 * best[0] / base:+.1f}%)"
    for nb in NEAR.get(b, []):
        if nb in full and name in full[nb][1]:
            d = full[nb][1][name]
            note += f" | nearby bs{nb}: {d[0]:+.1f}/{d[1]:+.1f}" + (" SLOWER THAN B" if d[0] > 0 else "")
        elif nb in full:
            note += f" | nearby bs{nb}: {name} not measured"
    notes.append(note)
print("# ---- r20 table picked by r20/pick_table.py from " + os.path.basename(log) + f" (>= {mn}% FULL, mean and median)")
for n in notes:
    print("# " + n)
print("WS_TABLE = {")
for b, e in sorted(table.items()):
    print(f"    {b}: {e!r},")
print("}")
