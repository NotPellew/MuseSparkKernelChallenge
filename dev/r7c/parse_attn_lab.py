"""Summarise the r7 attention lab check: LAB r7 lines + per-shape judge times vs the board's scored run.
usage: python dev/r7c/parse_attn_lab.py <job json> <board job json>"""
import json
import sys

d = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2]))
log = d.get("log_tail") or ""
for l in log.splitlines():
    if l.startswith("LAB r7") or "built in" in l or l.startswith("[init]"):
        print(l[:1500])
s = d.get("summary") or {}
print("summary", {k: s.get(k) for k in ("passed", "speedup", "speedup_ci", "tests", "tests_passed", "error")})
bt = {json.dumps(x["case"], sort_keys=True): x for x in b.get("benchmarks", [])}
for x in d.get("benchmarks", []):
    c = x["case"]
    k = json.dumps(c, sort_keys=True)
    o = bt.get(k)
    lab = f"{c.get('layer', '')[:4]} B{c.get('batch')} L{c.get('q_len', 1)}"
    print(f"{lab:16s} sglang {x['baseline_ns']/1e3:8.2f} ours {x['median_ns']/1e3:8.2f} x{x['paired_ratio']:.3f}"
          + (f"  board {o['median_ns']/1e3:8.2f}" if o else ""))
