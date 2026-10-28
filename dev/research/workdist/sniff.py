"""Print whether an ncu raw export carries per-SM instance lists."""
import csv
import sys

raw, details = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""
rows = list(csv.reader(open(raw, errors="replace")))
# raw page starts with a header row whose first cell is ID, sometimes after a preamble
h = next(i for i, r in enumerate(rows) if r and r[0] == "ID")
hdr, body = rows[h], [r for r in rows[h + 2:] if r and r[0][:1].isdigit()]
print(f"sniff rows={len(body)} cols={len(hdr)}")
wide = []
for j, name in enumerate(hdr):
    best = 0
    for r in body[:8]:
        if j < len(r) and r[j].count(";") > best:
            best = r[j].count(";")
    if best >= 16:
        wide.append((best, name))
wide.sort(reverse=True)
print("wide instance columns (semicolons, name):")
for n, name in wide[:25]:
    print(f"  {n:4d}  {name}")
if not wide:
    print("  none")
if details:
    text = open(details, errors="replace").read()
    print(f"details bytes={len(text)} WorkloadDistribution={'Workload Distribution' in text or 'WorkloadDistribution' in text}")
    for key in ("sm__cycles_active", "per SM", "SM ["):
        print(f"  details contains {key!r}: {key in text}")
