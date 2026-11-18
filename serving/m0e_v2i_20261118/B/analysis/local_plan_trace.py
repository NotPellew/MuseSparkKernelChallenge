"""Isolated Kineto ranges, cold-memory lower bounds and lane drawings for local_plan.py."""
import csv
from html import escape
import json
from pathlib import Path


def floor(op, t, actual):
    n, rows, live = t*8, actual["padded_rows"], actual["routes"]
    l, cap = actual["leaves"], actual["capacity"]
    hist = 4*32*((n+255)//256)
    nbytes, reason = {
        "_count_tiles": (4*n + hist, "read ids and write all histogram records"),
        "_count_leaf_tiles": (4*n + hist, "read ids and write all dyadic-leaf histogram records"),
        "_prefix_tiles": (2*hist, "in-place prefix, unique hist bytes read and written"),
        "_init_rows": (rows*(8+8*4+8*4)+32*4, "write all A token/ID/weight rows, read final counts"),
        "_scatter_tile": (8*n+8*live+hist, "read ids and prefix, write positions and live int64 token rows"),
        "_choose_pass": (4*l*(32+2*32+3), "read leaf-end histogram vectors, write layouts and bounds"),
        "_init_pass_rows": (4*l*(cap+1+cap*64+32+1),
                            "all leaves write capacity-sized owners and int32 tokens, read ends and lower bounds"),
        "_scatter_leaf_tile": (8*n+4*live+hist+4*l*(32+1),
                               "read ids, prefixes and leaf offsets, write positions and live int32 token rows"),
    }.get(op["name"],(None,"no operand inventory"))
    b = op.get("args",{}).get("bytes")
    if b:
        if op["cat"] == "gpu_memset":
            nbytes, reason = int(b), "device fill"
        elif "DtoD" in op["name"]:
            nbytes, reason = 2*int(b), "cold device read and write"
        else:
            reason = "host link service and fixed latency unknown; bytes recorded by Kineto"
    # As in candidate A's local_floors.py: decimal GDDR7 peak of this RTX.
    # These compulsory logical bytes can hit L2; this assumes cold traffic.
    lower = nbytes/896000 if nbytes else None
    return nbytes,lower,(op["dur"]/lower if lower else None),reason


def write_table(path, rows):
    with path.open("x") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)


def profile(out, arm, size, plan, ids, actual, torch):
    for _ in range(5):
        plan(ids)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = plan(ids)
    torch.cuda.synchronize()
    alloc = torch.cuda.max_memory_allocated()-before
    del result
    name = f"{arm}-{size}"
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        with torch.profiler.record_function("local-plan-complete"):
            with torch.profiler.record_function("local-plan-enqueue"):
                result=plan(ids)
            torch.cuda.synchronize()
    del result
    src = out/f"{name}.trace.json"
    prof.export_chrome_trace(str(src))
    events = json.loads(src.read_text())["traceEvents"]
    def annotation(label):
        matches = [e for e in events if e.get("ph")=="X" and e.get("cat")=="user_annotation" and e.get("name")==label]
        if len(matches)!=1:
            raise ValueError(f"missing or duplicate profile annotation: {label}")
        return matches[0]
    outer, enqueue = annotation("local-plan-complete"), annotation("local-plan-enqueue")
    start,end=outer["ts"],outer["ts"]+outer["dur"]
    def within(e):
        return e.get("ph")=="X" and start<=e["ts"]<=e["ts"]+e["dur"]<=end
    submits = [e for e in events if within(e) and e.get("cat") in ("cuda_runtime","cuda_driver")]
    api = {e.get("args",{}).get("correlation"):e for e in submits if e.get("args",{}).get("correlation") is not None}
    ops=sorted((e for e in events if within(e) and e.get("cat") in ("kernel","gpu_memcpy","gpu_memset")),key=lambda e:e["ts"])
    copies=[e for e in ops if "dtoh" in e["name"].lower()]
    want=["_count_tiles","_prefix_tiles","_init_rows","_scatter_tile"] if arm=="A" else [
          "_count_leaf_tiles","_prefix_tiles","_choose_pass","_init_pass_rows","_scatter_leaf_tile"]
    if [e["name"] for e in ops if e["cat"]=="kernel"] != want:
        raise ValueError(f"{name}: actual CUDA kernel chain differs from the sealed planner")
    if (arm=="A" and [e["args"].get("bytes") for e in copies]!=[128]) or (arm=="B" and copies):
        raise ValueError(f"{name}: unexpected device-to-host copies")
    def submit(e):
        return api.get(e["args"].get("correlation"))
    def cause(e, previous):
        call = submit(e)
        if call is None: return "no correlated submit"
        if call["ts"]>previous: return "host submitted after preceding GPU activity"
        return "already submitted; scheduling or dependency unresolved"
    devrows=[]
    for stream in sorted({e["args"]["stream"] for e in ops}):
        stream_ops=[e for e in ops if e["args"]["stream"]==stream]
        for i,e in enumerate(stream_ops):
            s,d=e["ts"],e["dur"]
            last=stream_ops[i-1]["ts"]+stream_ops[i-1]["dur"] if i else start
            nxt=stream_ops[i+1] if i+1<len(stream_ops) else None
            api_evt=submit(e)
            b,floor_us,ratio,why=floor(e,size,actual)
            devrows.append(dict(arm=arm,tokens=size,op=e["name"],stream=stream,start_us=s-start,duration_us=d,
                                wait_before_us=s-last,wait_after_us=(nxt["ts"] if nxt else end)-(s+d),
                                before_reason=cause(e,last),after_reason=cause(nxt,s+d) if nxt else "host completion and return",
                                api=api_evt["name"] if api_evt else None,
                                api_start_us=api_evt["ts"]-start if api_evt else None,
                                trace_bytes=e.get("args",{}).get("bytes"),cold_bytes=b,cold_floor_us=floor_us,
                                duration_over_floor=ratio,floor_basis=why))
    hostrows=[]
    for tid in sorted({str(e["tid"]) for e in submits}):
        ordered=sorted((e for e in submits if str(e["tid"])==tid),key=lambda e:e["ts"])
        for i,e in enumerate(ordered):
            s,d=e["ts"],e["dur"]
            last=ordered[i-1]["ts"]+ordered[i-1]["dur"] if i else start
            nxt=ordered[i+1]["ts"] if i+1<len(ordered) else end
            hostrows.append(dict(arm=arm,tokens=size,thread=tid,api=e["name"],start_us=s-start,duration_us=d,
                                 gap_before_us=s-last,gap_after_us=nxt-(s+d),
                                 gap_basis="intervening host/framework time; nested API scopes may overlap"))
    write_table(out/f"{name}-ops.csv",devrows)
    write_table(out/f"{name}-host.csv",hostrows)
    (out/f"{name}-range.json").write_text(json.dumps(dict(wall_us=end-start,host_start_us=enqueue["ts"]-start,
                        return_us=enqueue["ts"]+enqueue["dur"]-start,peak_delta_bytes=alloc,metadata=actual,
                        d2h_bytes=sum(e["args"]["bytes"] for e in copies)),indent=2))


def draw_lanes(out, t):
    lanes=[]
    right=0
    arrows=[]
    for arm in ("A","B"):
        info=json.loads((out/f"{arm}-{t}-range.json").read_text())
        right=max(right,info["wall_us"])
        host=len(lanes)
        lanes.append((arm+" host",[(info["host_start_us"],info["return_us"]-info["host_start_us"],"planner until host return","#6c8392")]))
        with (out/f"{arm}-{t}-ops.csv").open() as f: events=list(csv.DictReader(f))
        for sid in sorted({r["stream"] for r in events}):
            rec=[r for r in events if r["stream"]==sid]
            lane=len(lanes)
            lanes.append((f"{arm} stream {sid}",[(float(r["start_us"]),float(r["duration_us"]),r["op"],
                    "#d98128" if "DtoH" in r["op"] else ("#367c8c" if arm=="A" else "#348468")) for r in rec]))
            d2h=next((r for r in rec if "DtoH" in r["op"]),None)
            init=next((r for r in rec if r["op"]=="_init_rows" and r["api_start_us"]),None)
            if d2h and init:
                arrows.append((lane,float(d2h["start_us"])+float(d2h["duration_us"]),host,float(init["api_start_us"])))
    h=90+42*len(lanes)
    x=lambda v:140+820*v/right
    y=lambda idx:46+42*idx
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 {h}">',
         '<defs><marker id="arrow" markerWidth="5" markerHeight="5" refX="5" refY="2.5" orient="auto"><path d="M0,0 L5,2.5 L0,5" fill="none" stroke="#ab6719"/></marker></defs>',
         '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#1a2d39">',
         f'<text x="12" y="23" font-size="15">RTX planner at {t:,} tokens · independent profiled calls</text>']
    for j,(label,events) in enumerate(lanes):
        svg.append(f'<text x="10" y="{y(j)+13}" font-size="12">{escape(label)}</text>')
        for st,dur,n,color in events:
            svg.append(f'<rect x="{x(st):.3f}" y="{y(j)}" width="{820*dur/right:.3f}" height="17" fill="{color}"><title>{escape(n)} {dur:.2f} µs</title></rect>')
    for f,t1,to,t2 in arrows:
        svg.append(f'<path d="M{x(t1):.2f} {y(f)} L{x(t2):.2f} {y(to)+17}" fill="none" stroke="#ab6719" stroke-dasharray="3 2" marker-end="url(#arrow)"><title>Host counts precede row initialization</title></path>')
    for i in range(6):
        svg.append(f'<text x="{x(i*right/5):.2f}" y="{h-22}" text-anchor="middle" font-size="11">{right*i/5:.0f}</text>')
    svg.append(f'<text x="960" y="{h-5}" text-anchor="end" font-size="11">Time since profiled call began (µs)</text></g></svg>')
    (out/f"lanes-{t}.svg").write_text("\n".join(svg))

