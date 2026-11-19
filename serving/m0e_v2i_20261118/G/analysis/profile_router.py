"""Condense the separate eager traces. The CSV timestamps are the source for the lanes."""
import csv
import html
from itertools import groupby
from pathlib import Path
import sys

evidence = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).resolve().parents[1]/"evidence"
events = list(csv.DictReader((evidence/"router_kernels.csv").open()))
rows_out, lanes = [], []
for (arm, count), group in groupby(events, key=lambda r: (r["arm"],int(r["rows"]))):
    group=list(group)
    origin=min(float(r["cpu_start_us"]) for r in group)
    lane=[]
    h,n,b=8192,256,(count+7)//8
    owned=count-7*b
    for i,r in enumerate(group):
        name=r["name"].lower()
        flops, nbytes, model=0,0,"unresolved auxiliary kernel"
        if any(w in name for w in ("gemm","cutlass","s168","xmma","mma_","tensorop")):
            flops,nbytes,model=2*count*h*n,(count*h+h*n)*2+count*n*4,"one dense BF16 GEMM, FP32 output"
        elif "add" in name:
            flops,nbytes,model=count*n,12*count*n,"in-place FP32 sum"
        elif "memset" in name:
            # PyTorch or cuBLAS can clear scratch as well as the full operand.
            nbytes=int(r.get("activity_bytes",0) or 0)
            model="device memset"
        elif "memcpy" in name:
            nbytes=2*int(r.get("activity_bytes",0) or 0)
            model="device copy, source + destination"
        elif "fill" in name:
            # Only the helper's explicit zero initialization writes the BF16 operand.
            # Record no inferred byte count for other fills.
            if arm=="G" and int(r["op"])==0:
                nbytes,model=count*h*2,"zero original-shape BF16 operand"
        # 896 GB/s is the RTX streaming reference used in F's boundary report.
        # Each GEMM reads the matrix operands once in this reference. L2 can serve hits.
        floor=nbytes/896e3
        duration=float(r["gpu_duration_us"])
        rows_out.append(dict(**r,gap_after_source=(group[i+1]["gap_source"] if i+1<len(group) else "end of arm"),operation=model,algorithm_flops=flops,one_pass_logical_bytes=nbytes,
                    streaming_reference_us=round(floor,4) if floor else "",
                    measured_over_streaming_reference=round(duration/floor,3) if floor else ""))
        for field, dur, kind in (("cpu_start_us","cpu_duration_us","CPU"),("gpu_start_us","gpu_duration_us","GPU")):
            lane.append((float(r[field])-origin,float(r[dur]),kind,r["name"] if kind=="GPU" else r["api"]))
    lanes.append((arm,count,lane))
with (evidence/"router_profile.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=rows_out[0],lineterminator="\n")
    w.writeheader()
    w.writerows(rows_out)
left,width=160,880
end=max(t+d for _,_,lane in lanes for t,d,_,_ in lane)
scale=width/end
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{95+50*len(lanes)}">',
     '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#17252e">',
     '<text x="16" y="23" font-size="17">Router projection on one RTX 5070 Ti</text>',
     '<text x="16" y="45" font-size="12">Each eager trace starts at its first correlated CPU API. Blue is CPU submission. Green is GPU execution.</text>']
for i in range(6):
    x=left+width*i/5
    svg += [f'<path d="M{x} 76v{50*len(lanes)}" stroke="#e2e6e8"/>',
            f'<text x="{x}" y="68" font-size="11" text-anchor="middle">{end*i/5:.0f} μs</text>']
for i,(arm,count,lane) in enumerate(lanes):
    y=82+50*i
    svg.append(f'<text x="16" y="{y+16}">{arm} · {count:,}</text>')
    for t,d,kind,label in lane:
        color="#28699f" if kind=="CPU" else "#167a5b"
        svg.append(f'<rect x="{left+t*scale:.2f}" y="{y+(12 if kind=="GPU" else 0)}" width="{max(.6,d*scale):.2f}" height="9" fill="{color}"><title>{html.escape(label)} {d:.2f} μs</title></rect>')
(evidence/"router_lanes.svg").write_text("\n".join(svg+["</g></svg>\n"]))
