#!/usr/bin/env python3
"""Exit 0 if Nebius Capacity Advisor says a preemptible gpu-h200-sxm 1gpu-16vcpu-200gb VM can likely start in
eu-north1 (availability HIGH or MEDIUM with available >= 1), else exit 1. Prints the levels. Read-only API call.
Note (Nebius docs): preemptible availability assumes "follow spot price"; if our pricing policy's max is below the
current spot price the start can still fail."""
import json, subprocess, sys, os
N = os.path.expanduser("~/.nebius/bin/nebius")
TENANT = "tenant-e00jxy01ws43wevdvc"
try:
    out = subprocess.run([N, "--profile", "okc-vm-control", "capacity", "resource-advice", "list", "--parent-id", TENANT,
                          "--format", "json"], capture_output=True, text=True, timeout=60).stdout
    items = json.loads(out).get("items", [])
except Exception as e:
    print(f"capacity: query failed ({e}); allowing the attempt"); sys.exit(0)
ok, seen = False, []
for it in items:
    sp, st = it.get("spec", {}), it.get("status", {})
    ci = sp.get("compute_instance", {})
    if sp.get("region") != "eu-north1" or ci.get("platform") != "gpu-h200-sxm" or ci.get("preset", {}).get("name") != "1gpu-16vcpu-200gb":
        continue
    p = st.get("preemptible", {}); lvl = p.get("availability_level", "?").replace("AVAILABILITY_LEVEL_", ""); av = p.get("available", 0)
    seen.append(f"{sp.get('fabric')}:{lvl}/{av}")
    if lvl in ("HIGH", "MEDIUM") and av >= 1: ok = True
print("capacity eu-north1 h200 1gpu preemptible:", " ".join(seen) or "no entry", "->", "OK" if ok else "LOW")
sys.exit(0 if ok else 1)
