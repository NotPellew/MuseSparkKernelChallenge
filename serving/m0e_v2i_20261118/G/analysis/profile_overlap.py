"""Render the two stream traces. Endpoints on the dashed join are adjacent measured kernels."""
import csv
import html
import json
from pathlib import Path
import sys

folder=Path(sys.argv[1])
raw_folder = Path(sys.argv[2]) if len(sys.argv) == 3 else None
result=json.loads((folder/"router_overlap.json").read_bytes())
rows=[]
plots=[]

def work(op, lane, tokens, copies, activity_bytes):
    """Logical single-pass traffic. A repeated remote tile can be served by L2."""
    name = op["name"].lower()
    local, hidden, pooled, experts = tokens//8, 8192, 4096, 256
    if "gemm" in name and lane == "main":
        return ("BF16 pool GEMM", 2*local*hidden*pooled,
                2*(local*hidden + hidden*pooled + local*pooled))
    if "gemm" in name:
        return ("BF16 router GEMM", 2*tokens*hidden*experts,
                2*(tokens*hidden + hidden*experts) + 4*tokens*experts)
    if "layer_norm" in name:
        return "pooled row norm", 0, 4*local*pooled + 2*pooled
    if "functor_add" in name:
        return "sum split-router logits", 0, 12*tokens*experts
    if "routing_kernel" in name:
        return "top-8, weights and packed IDs", 0, 4*(tokens*experts + experts + 3*tokens*8)
    if "direct_copy" in name:
        label,width,itemsize = next(copies,("unattributed copy",0,0))
        return label, 0, (local+tokens)*width*itemsize
    if "memcpy" in name:
        return "owned BF16 rows into router operand", 0, 4*local*hidden
    if "memset" in name:
        return "library workspace clear", 0, activity_bytes
    return "unattributed device operation", 0, None

for cell in result["cells"]:
    for arm,events in cell["eager"].items():
        activity = {}
        if raw_folder:
            trace = json.loads((raw_folder/f"{arm}-{cell['rows']}.json").read_bytes())
            activity = {(e["name"], e["args"]["stream"], e["dur"]): e["args"].get("bytes", 0)
                        for e in trace["traceEvents"] if e.get("cat") in {"gpu_memcpy","gpu_memset"}}
        copies = iter([("wide BF16 gather stand-in",8192,2),("pooled gather stand-in",4096,2)]
                      if arm == "F" else
                      [("pooled gather stand-in",4096,2),("logit gather stand-in",256,4)])
        streams=sorted({op["stream"] for op in events})
        assert len(streams)==2
        # The fused routing kernel runs on side in F and main in G.
        routed=[op for op in events if "rout" in op["name"].lower() or "topk" in op["name"].lower()]
        if routed:
            route_stream=routed[-1]["stream"]
            main=(route_stream if arm=="G" else next(s for s in streams if s!=route_stream))
        else:
            # The pool path contains the module's real RMSNorm.
            main=next(op["stream"] for op in events if "norm" in op["name"].lower())
        streams=[main,next(s for s in streams if s!=main)]
        for stream in streams:
            lane=[op for op in events if op["stream"]==stream]
            for i,op in enumerate(lane):
                previous=lane[i-1]["ts"]+lane[i-1]["dur"] if i else op["ts"]
                nxt=lane[i+1]["ts"] if i+1<len(lane) else op["ts"]+op["dur"]
                lane_name = "main" if stream==main else "side"
                operation, flops, nbytes = work(op, lane_name, cell["rows"], copies,
                    activity.get((op["name"], stream, op["dur"])))
                # NVIDIA's GB203 Table 5, dense BF16/FP32 and GDDR7 at reference boost.
                compute_us = flops/87.9e6
                memory_us = nbytes/896e3 if nbytes is not None else 0
                reference = max(compute_us, memory_us)
                rows.append(dict(arm=arm,tokens=cell["rows"],lane=lane_name,operation=operation,
                    GEMM_FLOPs=flops,one_pass_logical_bytes=nbytes,
                    roofline_reference_us=round(reference,4) if reference else "",
                    measured_over_reference=round(op["dur"]/reference,3) if reference else "",
                    **op,before_us=op["ts"]-previous,after_us=nxt-op["ts"]-op["dur"],
                    before_reason=("first op" if not i else "host submission after prior kernel" if op["submit"]>previous
                                   else "already submitted; GPU dependency or scheduling"),
                    after_reason=("last op on stream" if i+1==len(lane) else "next submission after completion"
                                  if lane[i+1]["submit"]>op["ts"]+op["dur"] else "queued successor or stream dependency")))
        plots.append((arm,cell["rows"],streams,events))
with (folder/"overlap_operations.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
end=max(op["ts"]+op["dur"] for *_,events in plots for op in events)
left,width=170,910
scale=width/end
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{110+66*len(plots)}"><defs><marker id="arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6" fill="#684597"/></marker></defs>',
     '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#162733">',
     '<text x="14" y="24" font-size="19">Pool and router on the local RTX</text>',
     '<text x="14" y="46" font-size="12">Top row is main, bottom is router. Device copies model remote ranks. Dashed arrows mark the source-level join before G’s logit gather.</text>']
for i in range(6):
    x=left+width*i/5
    svg.append(f'<path d="M{x} 73v{66*len(plots)}" stroke="#e0e4e8"/><text x="{x}" y="68" font-size="11" text-anchor="middle">{end*i/5:.0f} μs</text>')
for i,(arm,count,streams,events) in enumerate(plots):
    y=86+i*66
    svg.append(f'<text x="14" y="{y+15}">{arm} · {count:,}</text>')
    for op in events:
        ix=streams.index(op["stream"])
        x=left+op["ts"]*scale
        svg.append(f'<rect x="{x:.2f}" y="{y+15*ix}" width="{max(.6,op["dur"]*scale):.2f}" height="10" fill="{["#2c7392","#207052"][ix]}"><title>{html.escape(op["name"])} {op["dur"]:.2f} μs</title></rect>')
    if arm=="G":
        side_end=max(op["ts"]+op["dur"] for op in events if op["stream"]==streams[1])
        following=[op for op in events if op["stream"]==streams[0] and op["ts"]>=side_end]
        if following:
            svg.append(f'<path d="M{left+side_end*scale:.2f} {y+19} L{left+following[0]["ts"]*scale:.2f} {y+9}" stroke="#684597" stroke-dasharray="3 2" marker-end="url(#arrow)"/>')
(folder/"overlap_lanes.svg").write_text("\n".join(svg+["</g></svg>\n"]))
