"""Export GPU lanes and correlated CPU submissions for the six independent profiler calls."""
import csv
import html
import json
import sys
from pathlib import Path

work, out = map(Path, sys.argv[1:])
probe = json.loads((work / "norm_probe.json").read_bytes())
assert probe == json.loads((out / "norm_probe.json").read_bytes())
records, lanes = [], []
for case in probe["timings"]:
    for arm, info in case["arms"].items():
        tag = f"{arm}-{case['tokens']}"
        events = json.loads((work / f"{tag}.json").read_bytes())["traceEvents"]
        apis = [e for e in events if e.get("cat") in ("cuda_driver", "cuda_runtime") and "dur" in e]
        kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
        assert [k["name"] for k in kernels] == [r["kernel"] for r in info["eager_kernel_trace"]]
        core = []
        for k in kernels:
            launch, = [e for e in apis if "Launch" in e["name"] and e["args"].get("correlation") == k["args"]["correlation"]]
            core.append((k, launch))
        origin = min(e["ts"] for _, e in core)
        fence = min((e for e in apis if "Synchronize" in e["name"] and e["ts"] >= core[-1][1]["ts"]),
                    key=lambda e: e["ts"])
        spans = [(fence["ts"]-origin, fence["dur"], "wait", fence["name"])]
        last_end = origin
        for i, (k, launch) in enumerate(core):
            end = k["ts"] + k["dur"]
            assert k["args"]["stream"] == kernels[0]["args"]["stream"]
            next_start = core[i+1][0]["ts"] if i+1 < len(core) else fence["ts"] + fence["dur"]
            pre = "launch-to-first-kernel dispatch" if i == 0 else (
                "next CPU launch began after prior kernel ended" if launch["ts"] > last_end else
                "same-stream scheduling, cause unresolved")
            after = "end of host synchronization" if i+1 == len(core) else (
                "next CPU launch began after kernel ended" if core[i+1][1]["ts"] > end else
                "same-stream scheduling, cause unresolved")
            floor = 4 * info["rows"] * probe["width"] / 896e3
            records.append(dict(arm=arm, tokens=case["tokens"], rows=info["rows"], kernel=k["name"],
                stream=k["args"]["stream"], execution_us=k["dur"], pre_gap_us=k["ts"]-last_end, pre_reason=pre,
                post_gap_us=next_start-end, post_reason=after, launch_api_us=launch["dur"],
                clean_graph_us=1000*info["median_ms"], whole_norm_read_write_floor_us_896GBs=floor,
                graph_over_ref=1000*info["median_ms"]/floor))
            spans.extend(((launch["ts"]-origin, launch["dur"], "api", launch["name"]),
                          (k["ts"]-origin, k["dur"], "gpu", k["name"])))
            last_end = end
        lanes.append((tag, spans))
with (out / "norm_kernels.csv").open("w") as f:
    writer = csv.DictWriter(f, records[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
end = max(t+d for _, spans in lanes for t,d,_,_ in spans)
scale = 760 / end
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1010" height="435" viewBox="0 0 1010 435">',
       '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#20252b">',
       '<text x="18" y="23" font-size="17">Pre-expert RMSNorm on RTX 5070 Ti</text>',
       '<text x="18" y="45" font-size="12">Separate eager calls. CPU launch in blue, device synchronize in gray, GPU execution in green.</text>']
for i in range(5):
    t=end*i/4
    x=170+t*scale
    svg.append(f'<path d="M{x:.1f} 77v347" stroke="#ddd"/><text x="{x:.1f}" y="71" font-size="11">{t:.0f} µs</text>')
for i,(label,spans) in enumerate(lanes):
    y=86+55*i
    svg.append(f'<text x="18" y="{y+15}" font-size="14">{label}</text><text x="103" y="{y+4}" font-size="10">CPU</text><text x="103" y="{y+22}" font-size="10">GPU</text>')
    for t,d,kind,name in spans:
        color={"api":"#286a9b","wait":"#969da3","gpu":"#197157"}[kind]
        svg.append(f'<rect x="{170+t*scale:.2f}" y="{y+(13 if kind=="gpu" else -4)}" width="{max(.6,d*scale):.2f}" height="9" fill="{color}"><title>{html.escape(name)} {d:.2f} µs</title></rect>')
(out/"norm_lanes.svg").write_text("\n".join(svg+["</g></svg>\n"]))
