"""Write every device activity and submit gap for the two independent Nsight passes."""
import csv
import html
import json
from pathlib import Path
import re
import sqlite3

import spec


def profile(root, tag, arm, size):
    db = root / f"{tag}.sqlite"
    require = spec.require
    require(db.is_file(), f"missing trace {tag}")
    con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    try:
        regions = con.execute("SELECT text, start, end FROM NVTX_EVENTS WHERE end IS NOT NULL").fetchall()
        apis = {c: (s, e, n, tid) for c, s, e, n, tid in con.execute("""
            SELECT correlationId,start,end,value,globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME JOIN StringIds ON nameId=id""")}
        ops = [(s, e, stream, c, name, "kernel", 0) for s, e, stream, c, name in con.execute("""
            SELECT start,end,streamId,correlationId,value FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON demangledName=id""")]
        tables = {t[0] for t in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for tbl, kind in [("CUPTI_ACTIVITY_KIND_MEMSET", "memset"), ("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy")]:
            if tbl in tables:
                typ = "copyKind" if kind == "memcpy" else "0"
                ops.extend((s, e, stream, c, f"{kind} {k}", kind, n)
                           for s, e, stream, c, n, k in con.execute(
                               f"SELECT start,end,streamId,correlationId,bytes,{typ} FROM {tbl}"))
    finally:
        con.close()
    cells = json.loads((root / f"{tag}.json").read_text())["cells"]
    covered = set()
    counts = {}
    with ((root / f"{tag}-ops.csv").open("w") as f,
          (root / f"{tag}-host.csv").open("w") as host,
          (root / f"{tag}-phases.csv").open("w") as phases):
        writer = csv.writer(f)
        host_writer = csv.writer(host)
        host_writer.writerow("cell mode rep thread api start_us execution_us preceding_host_gap_us following_host_gap_us".split())
        phase_writer = csv.writer(phases)
        phase_writer.writerow("cell mode rep wall_us before_first_projection_us projections_us grouped_gather_us inactive_grouped_grid_us d2h_calls d2h_bytes d2h_device_us post_d2h_pre_projection_sync_us after_last_projection_us".split())
        writer.writerow("cell mode rep stream name us start_us pre_gap_us pre_reason post_gap_us post_reason bytes leaf live_tiles useful_routes floor_us padded_floor_us execution_over_padded_floor floor_basis".split())
        for region, left, right in regions:
            if not region or not region.startswith("BTRACE "):
                continue
            _, seen_arm, key, mode, rep = region.split()
            require(seen_arm == arm and (key, mode, rep) not in covered, "bad trace arm or duplicate range")
            covered.add((key, mode, rep))
            work = sorted(o for o in ops if left <= o[0] < o[1] <= right)
            require(work, f"{tag}: empty {region}")
            kernel_names = [o[4] for o in work if o[5] == "kernel"]
            grouped = [n for n in kernel_names if "grouped_projection" in n]
            gathers = [n for n in kernel_names if "grouped_gather" in n]
            idle_us = 0.0
            if arm == "B":
                ordered = [o for o in work if any(n in o[4] for n in ("grouped_gather","grouped_projection","_pass_norm_kernel"))]
                kinds = []
                for op in ordered:
                    if "grouped_gather" in op[4]:
                        kinds.append("gather")
                    elif "_pass_norm_kernel" in op[4]:
                        kinds.append("finalize")
                    else:
                        variant = re.search(r"grouped_projection<(?:\(bool\))?(false|0|true|1)>",op[4])
                        require(variant is not None,"unknown projection kernel")
                        kinds.append("down" if variant[1] in ("true","1") else "up")
                require(kinds==["gather","up","down","finalize"]*spec.leaf_count(size),"wrong device launch order")
                # Real R/U/S fit the unsplit root, proven from the actual owner
                # tensors before profiling. All later leaf grids return early.
                idle_us = sum(o[1]-o[0] for o in ordered[4:])/1000
                require(len(gathers) == spec.leaf_count(size) and len(grouped) == len(gathers) * 2 and len(set(grouped)) == 2,
                        f"{tag}: actual device kernels do not match B at {region}")
            else:
                require(not grouped and not gathers and
                        len([n for n in kernel_names if "muse_wgs::" in n]) == len(cells[key]["path"]["legacy_rows"]),
                        f"{tag}: wrong legacy kernels at {region}")
            d2h = [op for op in work if op[4] == "memcpy 2"]
            require((arm == "A" and d2h) or (arm == "B" and not d2h), f"{tag}: unexpected D2H activity at {region}")
            gpu_expert = [op for op in work if ("grouped_projection" in op[4] if arm == "B" else "muse_wgs::" in op[4])]
            us = lambda ns: ns / 1000
            host_ops = [(a,b,n,tid,c) for c,(a,b,n,tid) in apis.items() if left <= a <= b <= right]
            sync_us = 0
            for tid in sorted({r[3] for r in host_ops}):
                events = sorted(o for o in host_ops if o[3] == tid)
                for idx, (a,b,n,_,c) in enumerate(events):
                    previous = events[idx-1][1] if idx else left
                    following = events[idx+1][0] if idx+1 < len(events) else right
                    # Count only waits following the correlated D2H copy, before the first projection.
                    if "Synchronize" in n and apis.get(c) and any(op[3] in apis and apis[op[3]][3] == tid and
                            apis[op[3]][0] <= a <= b <= gpu_expert[0][0] for op in d2h):
                        sync_us += us(b-a)
                    host_writer.writerow([key,mode,rep,tid,n,us(a-left),us(b-a),us(a-previous),us(following-b)])
            phase_writer.writerow([key,mode,rep,us(right-left),us(gpu_expert[0][0]-left),
                                   us(sum(op[1]-op[0] for op in gpu_expert)),
                                   us(sum(op[1]-op[0] for op in work if "grouped_gather" in op[4])),
                                   idle_us,len(d2h),sum(op[6] for op in d2h),us(sum(op[1]-op[0] for op in d2h)),
                                   sync_us,us(right-gpu_expert[-1][1])])
            marker = [(n, s, e) for n, s, e in regions if n and left <= s < e <= right and
                      (n.startswith("legacy-") or n.startswith("grouped-"))]
            v = []
            for sid in sorted({op[2] for op in work}):
                seq = [o for o in work if o[2] == sid]
                for i, (s, e, stream, corr, name, kind, nb) in enumerate(seq):
                    prev = seq[i-1][1] if i else left
                    nex = seq[i+1] if i+1 < len(seq) else None
                    def reason(c, cutoff):
                        api = apis.get(c)
                        if not api:
                            return "no correlated submit API; graph or dependency unresolved"
                        return ("late host submission" if api[0] > cutoff else
                                "queued before predecessor finished; scheduling/dependency unresolved")
                    leaf, tiles, routes = "", "", ""
                    padded_floor = ""
                    floor, basis = "", "work unavailable in trace"
                    if kind == "memset":
                        floor, basis = nb/4.8e6, "cold HBM write at nominal bandwidth"
                    if name == "memcpy 8":
                        floor, basis = 2*nb/4.8e6, "cold D2D read+write at nominal HBM bandwidth"
                    api = apis.get(corr)
                    owners = [n for n,a,b in marker if api and a<=api[0]<=api[1]<=b]
                    if owners and kind == "kernel":
                        lbl, = owners
                        if lbl.startswith("legacy-") and "muse_wgs::" in name:
                            rows = int(lbl.split("-")[1])
                            floor, basis = 6*rows*4096**2/989e6, "padded BF16 work at advertised dense boost peak"
                        if lbl.startswith("grouped-") and ("grouped_projection" in name or "grouped_gather" in name):
                            leaf = int(lbl.split("-")[1])
                            tiles = len(cells[key]["path"]["grouped_owners"][leaf])
                            routes = sum(cells[key]["counts"]) if leaf==0 else 0
                        if lbl.startswith("grouped-") and "grouped_projection" in name:
                            j = int(lbl.split("-")[1])
                            n = sum(cells[key]["counts"]) if j==0 else 0
                            factor = 2 if re.search(r"<(?:true|\(bool\)1)>", name) else (
                                4 if re.search(r"<(?:false|\(bool\)0)>", name) else None)
                            if factor:
                                padded = 64*len(cells[key]["path"]["grouped_owners"][j])
                                padded_floor = factor*padded*4096**2/989e6
                                floor, basis = factor*n*4096**2/989e6, "live leaf useful routes; zero for an idle grid; advertised dense BF16 boost peak"
                    if padded_floor == "":
                        padded_floor = floor
                    writer.writerow([key,mode,rep,stream,name,(e-s)/1000,(s-left)/1000,(s-prev)/1000,
                                     reason(corr,prev),((nex[0] if nex else right)-e)/1000,
                                     reason(nex[3],e) if nex else "range completion on host", nb,leaf,tiles,routes,floor,padded_floor,
                                     (e-s)/1000/padded_floor if padded_floor else "",basis])
                    v.append((stream, (s-left)/1000, (e-s)/1000, name))
            counts[region] = len(work)
            lane(root / f"{tag}-{key}-{mode}-{rep}.svg", region, v, (right-left)/1000)
    want = {(f"{size}-{s}", mode, str(rep)) for s in spec.SETS for mode in ("eager", "graph")
            for rep in range(spec.PROFILE_REPS)}
    require(covered == want, f"{tag}: incomplete trace ranges")
    return counts


def lane(path, title, operations, elapsed):
    # Stream-relative gaps are visible at the same scale on every lane of the call.
    streams = sorted({op[0] for op in operations})
    scale = 1050 / elapsed
    colors = {"grouped_projection": "#268876", "grouped_gather":"#568ca6", "muse_wgs::": "#7365b0",
              "memcpy": "#ce954a", "norm_weighted":"#b15a74", "_pass_norm_kernel":"#b15a74"}
    rows = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {42+34*len(streams)}">',
            f'<title>{html.escape(title)}</title><text x="8" y="18">{html.escape(title)} ({elapsed:.1f} us)</text>']
    for j, stream in enumerate(streams):
        y = 34+j*34
        rows.append(f'<text x="8" y="{y+13}">stream {stream}</text>')
        for s,t,d,n in operations:
            if s==stream:
                color = next((v for k,v in colors.items() if k in n), "#667783")
                rows.append(f'<rect x="{120+t*scale:.3f}" y="{y}" width="{d*scale:.3f}" height="15" fill="{color}">'
                            f'<title>{html.escape(n)} {d:.2f} us</title></rect>')
    path.write_text("".join(rows) + "</svg>\n")

