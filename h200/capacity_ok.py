#!/usr/bin/env python3
"""Exit 0 if Nebius Capacity Advisor says a preemptible gpu-h200-sxm 1gpu-16vcpu-200gb VM can likely start in
eu-north1 (availability HIGH or MEDIUM with available >= 1), else exit 1. Prints the levels. Read-only API call.
Note (Nebius docs): preemptible availability assumes "follow spot price"; if our pricing policy's max is below the
current spot price the start can still fail."""
import json, os, subprocess, sys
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
try:  # pricing policy: SCHEDULING_STATE_ALLOWED means the current spot price is within our max price
    pp = json.loads(subprocess.run([N, "--profile", "okc-vm-control", "billing", "pricing-policy", "list", "--parent-id",
                                    "project-e00pe1p1pr0086casabjam", "--format", "json"], capture_output=True, text=True, timeout=60).stdout)
    # use the policy the VM is actually attached to (Yannic switched it to "High" $3.10 on 2026-10-29); fall back to the old name
    try:
        conf = dict(l.strip().split("=", 1) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vmctl.conf")) if "=" in l and not l.lstrip().startswith("#"))
        iid = conf.get("VMCTL_INSTANCE_ID", "").strip().strip('"')
        inst = json.loads(subprocess.run([N, "--profile", "okc-vm-control", "compute", "instance", "get", "--id", iid, "--format", "json"],
                                         capture_output=True, text=True, timeout=60).stdout)
        follows = inst["spec"].get("follows_spot_price") is not None   # an empty {} marks "follow the spot price"
        pid = (inst["spec"].get("spot_pricing_policy") or {}).get("id")
    except Exception:
        follows, pid = False, None
    if follows and not pid:   # Yannic 2026-10-29 ~17:45Z: VM set to follow the spot price (no max): always schedulable
        raise StopIteration
    pol = [x for x in pp.get("items", []) if (x["metadata"]["id"] == pid if pid else x["metadata"]["name"] == "okc-h200-dev")]
    sched = pol[0]["status"].get("scheduling_state", "?") if pol else "?"
    if pol and sched != "SCHEDULING_STATE_ALLOWED": ok = False
    seen.append(f"pricing={sched.replace('SCHEDULING_STATE_','')} max={pol[0]['spec']['pricing']['max_price_v1']['max_price'] if pol else '?'}")
except StopIteration:
    seen.append("pricing=FOLLOWS_SPOT max=none")
except Exception as e:
    seen.append(f"pricing=? ({e})")
print("capacity eu-north1 h200 1gpu preemptible:", " ".join(seen) or "no entry", "->", "OK" if ok else "LOW")
sys.exit(0 if ok else 1)
