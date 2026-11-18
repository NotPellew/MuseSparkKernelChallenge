"""Retain measured operations and lanes, keeping Chrome trace files in managed scratch."""
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import sys

packet = Path(__file__).resolve().parents[1]
source = Path(sys.argv[1])
out = packet / "evidence/integration"
out.mkdir(exist_ok=True)
manifest = json.loads((source / "source-manifest.json").read_text())
assert manifest["candidate_patch_md5"] == hashlib.md5((packet / "patch.diff").read_bytes()).hexdigest()
(out / "source-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
inventory = json.loads((source / "integration-results.json").read_text())
for arm in ("parent", "candidate"):
    raw = source / (arm + "-prepare-verify.chrometrace.json")
    data = json.loads(raw.read_text())
    events = [e for e in data["traceEvents"] if e.get("ph") == "X"]
    ops = json.loads((source / (arm+"-trace-summary.json")).read_text())
    gpu = {(e["name"], e["ts"], str(e["args"]["stream"])): e for e in events
           if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")}
    regions = [e for e in events if e.get("cat")=="user_annotation" and e["name"].startswith("DFLASH/")]
    submits = {e["args"]["correlation"]:e for e in events if e.get("cat") in ("cuda_runtime","cuda_driver") and "correlation" in e.get("args",{})}
    records = []
    for row in ops["operations"]:
        e = gpu[row["op"], row["start_us"], row["stream"]]
        b = e.get("args", {}).get("bytes", "")
        # PCIe 5.0 x16 theoretical one-way payload ceiling ~63 GB/s. This
        # bound ignores protocol, setup latency and actual negotiated speed.
        transfer = "memcpy" in row["category"] and ("HtoD" in row["op"] or "DtoH" in row["op"])
        floor = b / 63000 if transfer and isinstance(b, int) else ""
        submit = submits.get(e["args"].get("correlation"))
        region = next((r["name"] for r in regions if submit and submit["tid"]==r["tid"] and
                       r["ts"] <= submit["ts"] < r["ts"]+r["dur"]), "fixture/outside")
        records.append(dict(**row, region=region, bytes_if_traced=b, pcie_floor_us=floor,
                            exec_over_pcie_floor=row["gpu_execution_us"]/floor if floor else ""))
    with (out/(arm+"-gpu.csv")).open("w") as f:
        w = csv.DictWriter(f,fieldnames=records[0]); w.writeheader(); w.writerows(records)
    with (out/(arm+"-host.csv")).open("w") as f:
        w = csv.writer(f); w.writerow(["lane","category","operation","start_us","duration_us","correlation"])
        for e in events:
            if e.get("cat") in ("cuda_runtime","cuda_driver","user_annotation","cpu_op"):
                w.writerow([e["tid"],e["cat"],e["name"],e["ts"],e["dur"],e.get("args",{}).get("correlation","")])
    # Render the actual queued preparation and verification, excluding setup
    # allocations. Runtime callbacks correlate host start times with GPU ops.
    start = min(e["ts"] for e in regions)
    end = max(e["ts"]+e["dur"] for e in regions)
    gpu_slice = [r for r in records if start <= r["start_us"] <= end+500
                 or r["region"].startswith("DFLASH/")]
    end = max([end]+[r["start_us"]+r["gpu_execution_us"] for r in gpu_slice])
    streams = sorted(set(r["stream"] for r in gpu_slice))
    lanes = ["CPU"] + ["CUDA "+s for s in streams]
    height, width = 68+len(lanes)*36, 1080
    sx = lambda v: 100+(v-start)*950/(end-start)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<defs><marker id="wait" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4" markerHeight="4" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="#703c6e"/></marker></defs>',
             f'<text x="10" y="20" font-family="sans-serif" font-size="14">{arm.capitalize()} · queued prepare and sampling · {(end-start)/1000:.3f} ms profiled</text>']
    for i,l in enumerate(lanes):
        y=48+i*36
        parts += [f'<text x="8" y="{y+9}" font-size="12">{l}</text>',f'<path d="M100 {y+6} h950" stroke="#ccc"/>']
    for e in regions:
        parts.append(f'<rect x="{sx(e["ts"]):.3f}" y="48" width="{max(.1,sx(e["ts"]+e["dur"])-sx(e["ts"])):.3f}" height="13" fill="#3c689a"><title>{escape(e["name"])}</title></rect>')
    for r in gpu_slice:
        y=48+36*(1+streams.index(r["stream"]))
        col="#d17b31" if r["category"]!="kernel" else "#28776e"
        parts.append(f'<rect x="{sx(r["start_us"]):.3f}" y="{y}" width="{max(.1,950*r["gpu_execution_us"]/(end-start)):.3f}" height="13" fill="{col}"><title>{escape(r["op"])} · {r["gpu_execution_us"]:.3f} µs</title></rect>')
    # The fixture clones the published mapping on its caller stream after each
    # prepare. Connect the last correlated plan op to this first consumer only
    # when they really ran on different streams. Coordinates are device times.
    for region in regions:
        words = region["name"].split("/")
        if words[2] != "prepare":
            continue
        writes = [r for r in gpu_slice if r["region"] == region["name"]]
        consumer = "/".join([*words[:2], "consumer", words[3]])
        reads = [r for r in gpu_slice if r["region"] == consumer]
        if not writes or not reads:
            continue
        last = max(writes, key=lambda r: r["start_us"] + r["gpu_execution_us"])
        first = min(reads, key=lambda r: r["start_us"])
        if last["stream"] == first["stream"]:
            continue
        x1 = sx(last["start_us"] + last["gpu_execution_us"])
        x2 = sx(first["start_us"])
        y1, y2 = [54 + 36 * (1 + streams.index(r["stream"])) for r in (last, first)]
        parts.append(f'<path d="M{x1:.3f} {y1} L{x2:.3f} {y2}" stroke="#703c6e" stroke-width=".8" marker-end="url(#wait)"><title>Prepare {words[3]} to caller-stream consumer</title></path>')
    (out/(arm+"-lanes.svg")).write_text("\n".join(parts+["</svg>"])+"\n")
    ops.pop("operations")
    ops["trace_sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
    (out/(arm+"-profile.json")).write_text(json.dumps(ops,indent=2)+"\n")
inventory["traces"] = ["parent-profile.json", "candidate-profile.json"]
(out/"results.json").write_text(json.dumps(inventory,indent=2)+"\n")
