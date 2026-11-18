"""Count launches and exposed late submits, without treating queued host calls as GPU stalls."""
import csv
from pathlib import Path
from statistics import median

d = Path(__file__).resolve().parents[1]
root = d.parents[2] / "h200/results/m0eb2_20261118_measure"
read = lambda p: list(csv.DictReader(p.open()))
rows = []
for size in (8192, 16384):
    prefix = str(root / f"trace-B-{size}")
    host, ops, phases = (read(Path(f"{prefix}-{suffix}.csv")) for suffix in ("host","ops","phases"))
    for phase in phases:
        if phase["mode"] != "graph":
            continue
        hits = lambda a: [r for r in a if all(r[k] == phase[k] for k in ("cell","mode","rep"))]
        api, work = hits(host), hits(ops)
        kernels = [r for r in api if "LaunchKernel" in r["api"]]
        submits = [r for r in api if "Launch" in r["api"]]
        # pre_gap includes device dispatch as well as CPU lateness. It is an upper bound on recoverable time.
        late = sum(float(r["pre_gap_us"]) for r in work if r["pre_reason"] == "late host submission")
        rows.append(dict(cell=phase["cell"],rep=phase["rep"],range_us=phase["wall_us"],
                         launches=len(kernels),graph_launches=sum("GraphLaunch" in r["api"] for r in api),
                         first_to_last_launch_end_us=round(max(float(r["start_us"])+float(r["execution_us"]) for r in submits)
                                                           -min(float(r["start_us"]) for r in submits),3),
                         late_classified_device_gap_us=round(late,3),
                         prefix_us=phase["before_first_projection_us"],empty_us=phase["inactive_grouped_grid_us"],
                         D2H=phase["d2h_calls"]))
with (d/"evidence/parent_host.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for key in sorted({r["cell"] for r in rows}):
    c=[r for r in rows if r["cell"]==key]
    print(key,{k:round(median(float(r[k]) for r in c),2) for k in list(c[0])[2:]})
