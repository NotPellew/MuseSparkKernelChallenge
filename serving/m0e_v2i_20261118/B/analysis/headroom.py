"""Recover the useful work and scheduled work of whole rank-local forwards from v28 evidence."""
import csv
from hashlib import md5
import json
import math
from pathlib import Path
import statistics

packet = Path(__file__).resolve().parents[1]
repo = packet.parents[2]
out = packet / "evidence"
src = repo / "serving/m0e_v2f_20261115/tests/sset_counts_v28.json"
data = json.loads(src.read_bytes())
# Each raw capture contains the same deterministic route inventory. Check
# the originals before associating the extracted arrays with the trace.
for file, digest in data["files"].items():
    assert md5((repo / file).read_bytes()).hexdigest() == digest
ranges = json.loads((packet.parent / "evidence/h200_ranges.json").read_bytes())
with (out / "floors.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow("rank,T,set,local_routes,active_experts,min_live,max_live,route_tiles,padded_rows,launches,BF16_TF,useful_floor_ms,padded_floor_ms,measured_WGS_ms,WGS_over_padded,WGS_over_useful,unique_bank_GB,logical_bank_GB,wall_ms,prefix_ms".split(","))
    for t in (8192, 16384):
        for rs in ("U", "S", "R"):
            hist = data[rs][str(t)]["L59.r0"]
            assert len(hist) == 32 and all(0 <= h <= t for h in hist)
            n = sum(hist)
            active = [h for h in hist if h]
            tiles = sum((h+63)//64 for h in hist)
            pad = tiles * 64
            tf = 6 * 4096**2 * n * 1e-12
            floor = tf / .989
            padded = 6 * 4096**2 * pad / 989e9
            rows = [r for r in ranges if r["arm"].startswith(f"G {t} {rs} ")]
            def ms(key):
                return statistics.median(r[key] for r in rows)/1000 if rows else ""
            measured = ms("WGS_us")
            w.writerow(["L59.r0", t, rs, n, len(active), min(active), max(active), tiles, pad,
                        (pad+383)//384, tf, floor, padded, measured,
                        measured/padded if rows else "", measured/floor if rows else "",
                        len(active)*27525120/1e9, tiles*27525120/1e9, ms("wall_us"), ms("before_first_WGS_us")])

# Sensitivity, holding all other phases at the measured r1 frontier. Use the
# same first-prompt-only chunk equivalent and interpolation as A's report.
base = list(csv.DictReader((packet.parent / "evidence/load_sensitivity.csv").open()))
result = json.loads(next((repo / "serving/m0e_v2g_20261116").glob("scored_run_711ba70c*.json")).read_bytes())["result"]
def at(curve, x):
    pts=sorted(curve)
    if x<=pts[0][0]:
        return pts[0][1]
    for (x0,y0),(x1,y1) in zip(pts,pts[1:]):
        if x<=x1:
            return y0 * (y1/y0)**(math.log(x/x0)/math.log(x1/x0))
    return pts[-1][1]
original = [(v["tok_s_per_user_e2e"],v["tok_s_per_gpu"]) for v in result["rungs"]]
with (out/"sensitivity.csv").open("w") as f:
    w=csv.writer(f)
    w.writerow(["increment_ms_over_A","total_ms_over_r1","users","incremental_frontier_pct_vs_A_scenario","frontier_score_vs_stock"])
    def scenario(us):
        seconds=60 * result["shape"]["first_turn"]/16384 * us/1e6
        ratios=[float(v["slot_wall_s"])/(float(v["slot_wall_s"])-seconds) for v in base]
        projected=[(x*r,y*r) for (x,y),r in zip(original,ratios)]
        return [float(row["baseline_scored"]) * at(projected,p["tok_s_per_user"])/at(original,p["tok_s_per_user"])
                for p,row in zip(result["frontier"]["points"],base)]
    a_saved = float(list(csv.DictReader((packet.parent/"evidence/local_summary.csv").open()))[-1]["paired_saved_us"])
    a=scenario(a_saved)
    for saving in (-500, 0, 500, 1000, 1500):
        new=scenario(a_saved+saving)
        for row,score,parent in zip(base,new,a):
            w.writerow([saving/1000,(saving+a_saved)/1000,row["users"],100*(score/parent-1),score])

ops=list(csv.DictReader((packet.parent/'evidence/h200_ops.csv').open()))
with (out/'prefix.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['rep','prefix_us','antecedent_device_us','late_submit_gap_us','queued_or_other_gap_us',
                'd2h_bytes','d2h_dma_us','gather_exec_whole_call_us','route_copy_whole_call_us','norm_exec_us'])
    for rep in range(5):
        seq=[op for op in ops if op['arm']==f'G 16384 U {rep}']
        idx=next(i for i,o in enumerate(seq) if 'muse_wgs::' in o['name'])
        pre=seq[:idx]
        def sumval(rs,key):
            return sum(float(o[key]) for o in rs)
        gaps=seq[:idx+1]
        copies=[o for o in pre if o['op']=='copy' and o['name']=='2']
        late=[o for o in gaps if o['preceding_gap_evidence']=='host submitted after preceding activity']
        w.writerow([rep,seq[idx]['relative_start_us'],sumval(pre,'execution_us'),sumval(late,'gap_before_us'),
                    sumval(gaps,'gap_before_us')-sumval(late,'gap_before_us'),'+'.join(o['bytes'] for o in copies),
                    sumval(copies,'execution_us'),
                    sumval([o for o in seq if 'vectorized_gather_kernel' in o['name']],'execution_us'),
                    sumval([o for o in seq[idx:] if o['op']=='copy' and o['name']=='8'],'execution_us'),
                    sumval([o for o in seq if 'route_norm' in o['name']],'execution_us')])
