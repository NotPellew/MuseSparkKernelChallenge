"""usage: python r8/show.py <okc status --json file | saved profiles/*.json> [log file] -> summary, per shape, key log lines."""
import json, sys
d = json.load(open(sys.argv[1]))
r = d.get("result") or d
s = r.get("summary") or {}
print("status", d.get("status"), "| speedup", s.get("speedup"), s.get("speedup_ci"))
names = ["bs1", "bs16", "bs32", "bs8", "bs128", "bs256"]
for i, b in enumerate(r.get("benchmarks") or []):
    print(f"  {names[i] if i < len(names) else i}: {b.get('status')} x{b.get('speedup', 0):.3f}  ours {b.get('median_ns', 0)/1e3:.1f} us"
          f"  sglang {b.get('baseline_ns', 0)/1e3:.1f} us")
log = r.get("log_tail") or ""
if len(sys.argv) > 2:
    log = open(sys.argv[2]).read()
for l in log.splitlines():
    if l.startswith(("[prepare]", "[build]", "[tune]", "[cal]", "[table]")) or " FULL " in l or " all |" in l \
            or (l.startswith("bs") and (" K1 " in l or " K2 " in l)) or "LAB" in l or "fail" in l.lower():
        print(l[:420])
