"""Attribute the four marked eager router calls in an unmodified Kineto trace."""
import csv
import hashlib
import html
import json
import sys
from pathlib import Path

packet = Path(__file__).resolve().parents[1]
raw = Path(sys.argv[1])
events = [e for e in json.loads(raw.read_text())["traceEvents"] if e.get("ph") == "X"]
regions = sorted((e for e in events if e.get("cat") == "user_annotation" and e["name"] in
                  ("router_b_full", "router_e_local")), key=lambda e: e["ts"])
assert len(regions) == 4
launches = {e["args"]["correlation"]: e for e in events if e.get("cat") in ("cuda_runtime", "cuda_driver")
            and "correlation" in e.get("args", {})}
cpu_ops = [e for e in events if e.get("cat") == "cpu_op"]
ops = []
for e in sorted(events, key=lambda e: e["ts"]):
    if e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
        continue
    launch = launches.get(e["args"].get("correlation"))
    if launch is None:
        continue
    indices = [i for i, r in enumerate(regions) if r["tid"] == launch["tid"] and
               r["ts"] <= launch["ts"] < r["ts"] + r["dur"]]
    if not indices:
        continue
    i, = indices
    r = regions[i]
    host_op = min((op for op in cpu_ops if op["tid"] == launch["tid"] and
                   op["ts"] <= launch["ts"] < op["ts"] + op["dur"]),
                  key=lambda op: op["dur"], default={}).get("name", "")
    ops.append({"region_index": i, "arm": r["name"], "stream": str(e["args"]["stream"]),
                "host_op": host_op, "kernel": e["name"], "host_submit_us": launch["ts"],
                "gpu_start_us": e["ts"], "gpu_exec_us": e["dur"],
                "submit_start_to_gpu_start_us": e["ts"] - launch["ts"]})
assert all(any(op["region_index"] == i for op in ops) for i in range(4))
for lane in sorted({r["stream"] for r in ops}):
    previous = None
    selected = [op for op in ops if op["stream"] == lane]
    for op in selected:
        if previous is None:
            gap, host_gap, reason = "", "", "capture edge"
        else:
            end = previous["gpu_start_us"] + previous["gpu_exec_us"]
            gap = max(0, op["gpu_start_us"] - end)
            host_gap = min(gap, max(0, op["host_submit_us"] - end))
            reason = ("next launch entered after prior completion" if host_gap > 0
                      else "next launch already entered; device scheduling or launch overhead unresolved")
        op.update(wait_before_us=gap, pre_submit_gap_us=host_gap, wait_before_evidence=reason)
        if previous is not None:
            previous.update(wait_after_us=gap, wait_after_evidence=reason)
        previous = op
    previous.update(wait_after_us="", wait_after_evidence="capture edge")

bandwidth = json.loads((packet.parent / "D/evidence/device-bandwidth.json").read_text())["theoretical_bytes_us"]
for op in ops:
    m = 16384 if op["arm"] == "router_b_full" else 2048
    k, n = 8192, 256
    # If cuBLAS uses an extra split-K kernel, a per-kernel allocation of FLOPs/bytes is unmeasured.
    peers = [o for o in ops if o["region_index"] == op["region_index"] and o["host_op"] == op["host_op"]]
    if op["host_op"] == "aten::mm" and len(peers) == 2:
        moved, flops = 2 * (m * k + k * n) + 4 * m * n, 2 * m * n * k
    elif op["host_op"] == "aten::add_" and len(peers) == 1:
        moved, flops = 12 * m * n, m * n
    else:
        moved, flops = None, None
    floor = moved / bandwidth if moved is not None else None
    op.update(algorithm_flops=flops, streaming_bytes_one_pass=moved,
              streaming_floor_us=floor, execution_over_streaming_floor=op["gpu_exec_us"] / floor if floor else None)
out = packet / "evidence"
with (out / "router_kernels.csv").open("w") as handle:
    writer = csv.DictWriter(handle, fieldnames=ops[0]); writer.writeheader(); writer.writerows(ops)
start = min(r["ts"] for r in regions)
end = max(r["gpu_start_us"] + r["gpu_exec_us"] for r in ops)
lanes = sorted({r["stream"] for r in ops})
width = lambda us: 920 * us / (end - start)
def rect(x, d, y, arm, title):
    color = "#236691" if arm == "router_b_full" else "#b45a1c"
    return (f'<rect x="{90 + width(x - start):.3f}" y="{y}" width="{max(0.16, width(d)):.3f}" height="18" '
            f'fill="{color}"><title>{html.escape(title)}</title></rect>')
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 144"><rect width="1040" height="144" fill="white"/>',
       '<g font-family="sans-serif" font-size="12">',
       f'<text x="8" y="18">Router at 16,384 tokens · actual submission and execution · {(end-start)/1000:.2f} ms</text>',
       '<text x="8" y="56">CPU</text>', '<text x="90" y="135" fill="#236691">Blue · B, all rows</text>',
       '<text x="230" y="135" fill="#b45a1c">Orange · E, one rank’s rows</text>']
for r in regions:
    svg.append(rect(r["ts"], r["dur"], 42, r["name"], r["name"]))
for j, lane in enumerate(lanes):
    y = 72 + j * 20
    svg.append(f'<text x="8" y="{y+13}">Stream {html.escape(lane)}</text>')
    for op in ops:
        if op["stream"] == lane:
            svg.append(rect(op["gpu_start_us"], op["gpu_exec_us"], y, op["arm"], op["kernel"]))
(out / "router_lanes.svg").write_text("\n".join(svg + ["</g></svg>"]) + "\n")
print("ROUTER_TRACE", len(ops), "GPU operations",
      hashlib.sha256(raw.read_bytes()).hexdigest(), "one-pass floors use 896.064 GB/s; device cache hits unmeasured")
