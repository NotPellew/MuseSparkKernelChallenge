"""Extract the two profiled lanes per arm from the independent Kineto traces."""
import argparse
import csv
import html
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("work", type=Path)
parser.add_argument("evidence", type=Path)
args = parser.parse_args()
cells = json.loads((args.work / "boundary_results.json").read_text())["cells"]
out = []
lanes = []
max_us = 0
for cell in cells:
    for arm, details in cell["arms"].items():
        tag = f"{cell['operator']}-{cell['T']}-{arm}"
        path = args.work / f"trace-{tag}.json"
        all_events = json.loads(path.read_text())["traceEvents"]
        ks = sorted((e for e in all_events if e.get("cat") == "kernel"), key=lambda x: x["ts"])
        assert len(ks) == details["measured_kernel_launch_count"] == 1
        kernel, = ks
        apis = [e for e in all_events if e.get("cat") in ("cuda_runtime", "cuda_driver")]
        launch, = [e for e in apis if "Launch" in e["name"] and
                   e.get("args", {}).get("correlation") == kernel["args"]["correlation"]]
        fence = next(e for e in sorted(apis, key=lambda e: e["ts"]) if "Synchronize" in e["name"]
                     and e["ts"] >= launch["ts"])
        begin = launch["ts"]
        lane = [(e["ts"] - begin, e["dur"]) for e in (launch, kernel, fence)]
        max_us = max(max_us, *(b + d for b, d in lane))
        lanes.append((tag, lane))
        # 896 GB/s from the local driver's existing device-bandwidth receipt in D.
        streaming_us = details["activation_io_bytes"] / 896000.
        out.append({"cell": tag, "rows": details["actual_rows"], "backend": details["backend"],
                    "kernel": kernel["name"], "stream": kernel["args"].get("stream"),
                    "clean_median_us": 1000. * details["median_ms"],
                    "profiled_kernel_us": kernel["dur"], "profiled_launch_api_us": launch["dur"],
                    "kernel_begin_from_launch_api_entry_us": kernel["ts"] - begin,
                    "kernel_begin_from_launch_api_return_signed_us": kernel["ts"] - begin - launch["dur"],
                    "sync_entry_from_launch_us": fence["ts"] - begin, "sync_host_duration_us": fence["dur"],
                    "sync_return_after_kernel_end_us": fence["ts"] + fence["dur"] - kernel["ts"] - kernel["dur"],
                    "pre_kernel_context": "idle input stream; launch/driver/dispatch interval, internal split unknown",
                    "post_kernel_context": "host requested device synchronization for profiler isolation",
                    "logical_io_bytes": details["activation_io_bytes"], "streaming_reference_us_at_896_GBs": streaming_us,
                    "clean_median_over_streaming_reference": details["median_ms"] * 1000 / streaming_us})
with (args.evidence / "boundary_kernels.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=out[0])
    writer.writeheader()
    writer.writerows(out)
width, start, plot = 1040, 205, 785
height = 104 + 49 * len(lanes)
scale = plot / max_us
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
       '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#222">',
       '<text x="10" y="22" font-size="17">Muse boundary kernels on RTX 5070 Ti</text>',
       '<text x="10" y="44" font-size="12">Each arm begins at its CPU launch API entry. Top lane: launch (blue), synchronization (gray). Bottom: GPU execution (green).</text>']
for i in range(5):
    t = max_us * i / 4
    x = start + t * scale
    svg += [f'<path d="M{x:.1f} 74V{height-15}" stroke="#e5e7eb"/>',
            f'<text x="{x:.1f}" y="68" font-size="11" text-anchor="middle">{t:.0f} µs</text>']
for i, (name, spans) in enumerate(lanes):
    y = 80 + 49 * i
    svg.append(f'<text x="10" y="{y+18}" font-size="13">{html.escape(name)}</text>')
    for n, ((time, duration), color) in enumerate(zip(spans, ("#2874a6", "#20775e", "#868d97"))):
        yoff = 15 if n == 1 else 0
        svg.append(f'<rect x="{start+time*scale:.2f}" y="{y+yoff}" width="{max(0.5,duration*scale):.2f}" height="10" fill="{color}"><title>{duration:.3f} µs</title></rect>')
svg.append('</g></svg>')
(args.evidence / "boundary_lanes.svg").write_text("\n".join(svg) + "\n")
print("BOUNDARY_PROFILE_EXTRACTED", len(lanes))
