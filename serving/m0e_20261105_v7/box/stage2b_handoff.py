#!/usr/bin/env python3
"""Host-side facts around stage 2b (standard library only): what a server left behind could change in stage 3.

  python3 -I stage2b_handoff.py snapshot --out before.json --docker "docker" --container NAME --scratch DIR
  python3 -I stage2b_handoff.py check    --out handoff.json --docker "docker" --container NAME --scratch DIR \
                                          --before before.json [--require-clean]

Records: whether the daemon still knows the stage 2b container; every host process whose command line names
sglang.launch_server or "sglang::" (SGLang's scheduler / detokenizer titles); GPU memory used and the compute processes
(nvidia-smi); MemAvailable; the stage 2b scratch; /dev/shm entries new since the snapshot (report only: they hold host
memory, which MemAvailable bounds, and cannot change numerics). `check --require-clean` exits 1 unless the container is
absent, no such process is alive, GPU memory used <= 1024 MiB with no compute process, MemAvailable >= 180,000 MiB and the
scratch is gone. Thresholds: GPU idle a few MiB (CLAIMED); the box had 199,095 MiB available before the gate run
(MEASURED, h200/results/gate_ops_20261104T190317Z/remote_operator/host_memory.log), so 180,000 leaves room for page cache
but not for a left-behind 133-GB hierarchical KV host pool (MEASURED size, session 3 job 0118).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

GPU_FREE_MIB = 1024
MEM_AVAILABLE_MIB = 180000


def run(cmd, timeout=20):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def facts(a) -> dict:
    rc, out = run(a.docker.split() + ["ps", "-a", "-q", "--filter", f"name=^{a.container}$"])
    container = None if rc != 0 else bool(out.strip())
    procs = []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == os.getpid():
            continue
        try:
            cmd = open(f"/proc/{d}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "sglang.launch_server" in cmd or "sglang::" in cmd:
            procs.append({"pid": int(d), "cmdline": cmd[:200]})
    rc1, used = run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    rc2, apps = run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"])
    mem = None
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                mem = int(line.split()[1]) // 1024
    except OSError:
        pass
    try:
        shm = sorted(os.listdir("/dev/shm"))
    except OSError:
        shm = None
    return {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "container_present": container, "sglang_processes": procs,
            "gpu_used_mib": int(used.split()[0]) if rc1 == 0 and used.split() else None,
            "gpu_compute_apps": [ln.strip() for ln in apps.splitlines() if ln.strip()] if rc2 == 0 else None,
            "mem_available_mib": mem, "scratch_present": os.path.exists(a.scratch), "dev_shm": shm}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("snapshot", "check"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--docker", required=True)
    ap.add_argument("--container", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--before")
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args()
    f = facts(a)
    if a.cmd == "check":
        before = {}
        try:
            before = json.load(open(a.before)) if a.before else {}
        except (OSError, ValueError):
            pass
        b_shm = set(before.get("dev_shm") or [])
        f["dev_shm_new"] = sorted(set(f["dev_shm"] or []) - b_shm) if f["dev_shm"] is not None else None
        problems = []
        if f["container_present"] is not False:
            problems.append(f"stage 2b container present or unknown ({f['container_present']})")
        if f["sglang_processes"]:
            problems.append(f"{len(f['sglang_processes'])} SGLang processes alive")
        if f["gpu_used_mib"] is None or f["gpu_used_mib"] > GPU_FREE_MIB:
            problems.append(f"GPU memory used {f['gpu_used_mib']} MiB > {GPU_FREE_MIB}")
        if f["gpu_compute_apps"] is None or f["gpu_compute_apps"]:
            problems.append(f"GPU compute processes {f['gpu_compute_apps']}")
        if f["mem_available_mib"] is None or f["mem_available_mib"] < MEM_AVAILABLE_MIB:
            problems.append(f"MemAvailable {f['mem_available_mib']} MiB < {MEM_AVAILABLE_MIB}")
        if f["scratch_present"]:
            problems.append("stage 2b scratch still present")
        f["problems"] = problems
        f["clean"] = not problems
    with open(a.out, "w") as fh:
        json.dump(f, fh, indent=1, sort_keys=True)
        fh.write("\n")
    if a.cmd == "check":
        print("HANDOFF CLEAN" if f["clean"] else "HANDOFF NOT CLEAN: " + "; ".join(f["problems"]))
        return 0 if (f["clean"] or not a.require_clean) else 1
    print("SNAPSHOT RECORDED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
