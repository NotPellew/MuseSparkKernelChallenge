"""Summarize replay_h200.json per (source dir, track): rows, min t/floor, max speedup, flags (numbers copied by script)."""
import collections, json, sys
from pathlib import Path
d = json.loads((Path(__file__).parent / "replay_h200.json").read_text())
by = collections.defaultdict(list)
for r in d["rows"]:
    src = r["src"].replace("../../", "")
    key = "/".join(src.split("/")[:3]) if src.startswith("dev/") else src.split("/")[0]
    by[(key, r["track"])].append(r)
print("| source | track | rows | min t/floor | at shape | max speedup vs SGLang | flags |")
print("|---|---|---|---|---|---|---|")
for (k, t), v in sorted(by.items()):
    ok = [r for r in v if r["t_over_floor"]]
    mn = min(ok, key=lambda r: r["t_over_floor"]) if ok else None
    sp = [r["speedup"] for r in v if r["speedup"]]
    fl = collections.Counter(f for r in v for f in r["flags"])
    print(f"| {k} | {t} | {len(v)} | {mn['t_over_floor']:.3f} | {mn['shape']} | {max(sp):.2f} |" if sp else
          f"| {k} | {t} | {len(v)} | {mn['t_over_floor']:.3f} | {mn['shape']} | n/a |", dict(fl) or "-", "|")
print(f"\ntotal rows {len(d['rows'])}, flagged {sum(1 for r in d['rows'] if r['flags'])}, skipped files {len(d['skipped'])}")
