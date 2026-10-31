"""Step 1 of the visuals: measured inputs -> data/*.json (CPU only, no GPU, no okc, no git).

Reads (never writes) the FT-1 decode run of 2026-10-31 (window B):
  h200/results/ft1/decode/p2/nsys_{cand,board}.sqlite + plan_{cand,board}.json   per-kernel start / end per replay (CUPTI)
  h200/results/ft1/decode/p1/time_main.json                                    clean CUDA-event time per shape (P1)
  h200/results/ft1/decode/ft1_decode.csv                                       FT-1 report rows (role floors, why, evidence)
  h200/results/ft1/phase_split/decode/phases_stamps.json                       in-kernel PDL-wait stamps (stack10 stamp copy)
and runs the repo's own floor pipeline (dev/research/timing_table/build_table.py, unchanged) with the window-B FINAL config on all 12 shapes, so every
per-kernel floor uses the same code and reference formula as the window-B final tables.

Writes: dev/research/visuals/data/trace_<side>.json, data/bridge/<side>/*.csv, data/tt/<side>/*, data/floors_<side>.json.
"""
from __future__ import annotations

import csv
import json
import os
import sqlite3
import statistics as st
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIS = HERE.parent
REPO = VIS.parents[2]
DATA = VIS / "data"
P2 = REPO / "h200/results/ft1/decode/p2"
TT = REPO / "dev/research/timing_table"
FINAL_CFG = REPO / "dev/research/windowB_results_2026-10-31/configs/final/windowB_ft1"
sys.dont_write_bytecode = True
for p in (REPO / "h200/spec/ft1", TT, TT / "tools"):
    sys.path.insert(0, str(p))

import ft1_report as R          # noqa: E402  FT-1's own nsys reader (segments, medians, rule A / B, gaps, overlap)
import ft1_trace as T           # noqa: E402
from tt.readers import ft       # noqa: E402  TASK.md scored-shape rows (label, weight)

SIDES = {"cand": "stack10", "board": "v2bw4"}
FILES = {"cand": "problems/decode_layer/stack/stack10/cand_stack10.py",
         "board": "problems/decode_layer/np2rr_v2b/cand_v2bw4.py"}
JUDGE_SOL = "problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.72eeacf87bc548ee.json"


def q(vals, f):
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(round(f * (len(s) - 1)))))]


def launch_info(db: Path):
    """start_ns -> launch config of every kernel (CUPTI kernel table, same DB as ft1_trace.read_sqlite)"""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    out = {}
    for r in con.execute("SELECT start, streamId, gridX, gridY, gridZ, blockX, blockY, blockZ, registersPerThread, "
                         "staticSharedMemory, dynamicSharedMemory, launchType, graphNodeId FROM CUPTI_ACTIVITY_KIND_KERNEL"):
        out[int(r[0])] = dict(stream=r[1], grid=[r[2], r[3], r[4]], block=[r[5], r[6], r[7]], regs=r[8],
                              smem=(r[9] or 0) + (r[10] or 0), launch_type=r[11], graph_node=r[12])
    streams = [r[0] for r in con.execute("SELECT DISTINCT streamId FROM CUPTI_ACTIVITY_KIND_KERNEL")]
    syncs = con.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION").fetchone()[0]
    corr = {int(a): int(b) for a, b in con.execute("SELECT start, correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL")}
    flush = sorted((int(a), int(b)) for a, b in con.execute(
        "SELECT k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName "
        "WHERE s.value = '_replica_flush'"))
    api = {int(c): (int(a), int(b), n) for a, b, c, n in con.execute(
        "SELECT r.start, r.end, r.correlationId, s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId "
        "WHERE s.value LIKE 'cudaGraphLaunch%'")}
    con.close()
    return out, streams, syncs, corr, flush, api


def host_side(reps, corr, flush, api):
    """per replay: the flush kernel before it (FT-1 driver's cold-L2 flush), the cudaGraphLaunch host call that enqueued it
    (same correlationId as the replay's kernels) -> medians in us"""
    import bisect
    fs = [f[0] for f in flush]
    head, fdur, lead, apidur = [], [], [], []
    for r in reps:
        t0 = r[0][0]
        j = bisect.bisect_left(fs, t0) - 1
        if j >= 0:
            head.append((t0 - flush[j][1]) / 1e3)
            fdur.append((flush[j][1] - flush[j][0]) / 1e3)
        a = api.get(corr.get(t0))
        if a:
            lead.append((t0 - a[1]) / 1e3)
            apidur.append((a[1] - a[0]) / 1e3)
    md = lambda v: st.median(v) if v else None   # noqa: E731
    return dict(head_us=md(head), head_p10=q(head, .1) if head else None, head_p90=q(head, .9) if head else None,
                flush_us=md(fdur), host_lead_us=md(lead), host_lead_min_us=min(lead) if lead else None,
                graph_launch_api_us=md(apidur), n=len(reps), n_api=len(lead))


def side_trace(side: str, tcases):
    db = P2 / f"nsys_{side}.sqlite"
    stats = R.nsys_side(P2, side)
    li, all_streams, nsync, corr, flush, api = launch_info(db)
    plan = json.loads((P2 / f"plan_{side}.json").read_text())
    tag = {p["idx"]: p["tag"] for p in plan["segments"]}
    shapes = []
    for idx, s in sorted(stats.items()):
        mode = tuple(s["names"])
        reps = [r for r in s["reps_abs"] if tuple(k[2] for k in r) == mode]
        per = [T.attribute(r) for r in reps]
        ks = []
        for i, k in enumerate(s["kernels"]):
            durs = [p[0][i]["dur"] / 1e3 for p in per]
            starts = [p[0][i]["start"] / 1e3 for p in per]
            cfgs = {json.dumps({kk: v for kk, v in li[r[i][0]].items() if kk != "graph_node"}, sort_keys=True) for r in reps}
            cfg = json.loads(sorted(cfgs)[0])
            ks.append(dict(pos=i, name=k["name"], short=T.short(k["name"]), dur=k["dur"], exA=k["exA"], exB=k["exB"],
                           gap=k["gap"], ovl=k["ovl"], start=k["start"], end=k["end"],
                           dur_p10=q(durs, .1), dur_p90=q(durs, .9), start_p10=q(starts, .1), start_p90=q(starts, .9),
                           launch=cfg, launch_variants=len(cfgs)))
        roles = T.roles("decode", list(mode), s["T"])
        for k, r in zip(ks, roles):
            k["role_ft1"] = r
        streams = sorted({li[r[i][0]]["stream"] for r in reps for i in range(len(r))})
        tc = tcases[idx]
        shapes.append(dict(idx=idx, tag=tag[idx], T=s["T"], label=tc["label"], text=tc["text"], load=tc["load"],
                           weight=tc["weight"], span=s["span_us"], span_p10=s["span_p10"],
                           span_p90=q([p[1] / 1e3 for p in per], .9), used=s["used"], dropped=s["dropped"],
                           streams=streams, kernels=ks, host=host_side(reps, corr, flush, api)))
        s.pop("reps_abs", None)
    return dict(side=side, file=SIDES[side], path=FILES[side], sqlite=str(db.relative_to(REPO)),
                streams_in_db=all_streams, sync_records_in_db=nsync, shapes=shapes)


def write_bridge(side, trace, tcases):
    """FT-2 'ft_nsys' bridge format, written exactly as tools/ft1_phase_split.write_bridge does (same columns / rounding),
    but for all 12 shapes (the window-B phase split wrote only its 5 ncu shapes)."""
    d = DATA / "bridge" / side
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "kernels_n.csv", "w", newline="") as fk, open(d / "gaps_n.csv", "w", newline="") as fg, \
            open(d / "shapes_n.csv", "w", newline="") as fs:
        wk, wg, ws = csv.writer(fk), csv.writer(fg), csv.writer(fs)
        wk.writerow(["shape_idx", "shape", "weight", "ordinal", "kernel", "dur_us", "dur_p10", "dur_p90", "excl_us", "overlap_us",
                     "start_us", "exclb_us"])
        wg.writerow(["shape_idx", "shape", "before_ordinal", "after_ordinal", "before", "after", "gap_us", "n_present"])
        ws.writerow(["shape_idx", "shape", "weight", "n", "n_odd", "n_kernels", "span_us", "span_p10", "span_p90", "head_us"])
        for s in trace["shapes"]:
            tc = tcases[s["idx"]]
            for k in s["kernels"]:
                wk.writerow([s["idx"], tc["label"], tc["weight"], k["pos"], k["name"], f"{k['dur']:.3f}", "", "", f"{k['exA']:.3f}",
                             f"{k['ovl']:.3f}", f"{k['start']:.3f}", f"{k['exB']:.3f}"])
                if k["gap"] > 0 and k["pos"] > 0:
                    prev = s["kernels"][k["pos"] - 1]["name"]
                    wg.writerow([s["idx"], tc["label"], k["pos"] - 1, k["pos"], prev, k["name"], f"{k['gap']:.3f}", s["used"]])
            ws.writerow([s["idx"], tc["label"], tc["weight"], s["used"], s["dropped"], len(s["kernels"]), f"{s['span']:.3f}",
                         f"{s['span_p10']:.3f}", "", ""])
    return d


def run_tt(side):
    """the window-B config of this side with the bridge dir of all 12 shapes and without the 5-shape phase inputs"""
    base = json.loads((FINAL_CFG / f"decode_{'stack10' if side == 'cand' else 'board'}.json").read_text())
    cfg = dict(base)
    cfg["table"] = f"visuals_decode_{SIDES[side]}_all12"
    cfg["inputs"] = [i for i in base["inputs"] if i["kind"] in ("judge_profile", "ft1_clean")]
    cfg["inputs"].insert(1, {"kind": "ft_nsys", "dir": str((DATA / "bridge" / side).relative_to(REPO))})
    cfg["preface"] = ("visuals: window-B FINAL config " + f"{FINAL_CFG.relative_to(REPO)}/decode_{'stack10' if side == 'cand' else 'board'}.json"
                      " with ft_nsys = all 12 shapes from nsys_" + side + ".sqlite (dev/research/visuals/build/extract.py); "
                      "phase inputs dropped (kernel floors only)")
    cdir = DATA / "tt" / side
    cdir.mkdir(parents=True, exist_ok=True)
    cpath = cdir / "config.json"
    cpath.write_text(json.dumps(cfg, indent=1))
    subprocess.run([sys.executable, "-B", str(TT / "build_table.py"), "--config", str(cpath), "--out", str(cdir), "--root", str(REPO)],
                   check=True, cwd=str(cdir), env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    rows = list(csv.DictReader(open(cdir / f"{cfg['table']}_numeric.csv")))
    keep = ("shape", "op_type", "kernel", "role", "clean_us", "dur_us", "excl_rule_a_us", "excl_rule_b_us", "overlap_us",
            "bytes_floor_mb", "flop_floor_gflop", "byte_floor_nominal_us", "flop_floor_nominal_us", "floor_nominal_us",
            "binding_nominal", "byte_floor_achievable_us", "floor_achievable_us", "binding_achievable", "achievable_bw_tbps",
            "floor_note", "floor_kind", "floor_latency_us", "excess_ratio_nominal", "excess_ratio_achievable", "gain_achievable_us", "achievable_basis", "gain_nominal_us", "time_moved", "time_moved_detail", "role_source")
    kern = [{k: r[k] for k in keep} for r in rows if r["op_type"] == "kernel"]
    tots = list(csv.DictReader(open(cdir / f"{cfg['table']}_shape_totals.csv")))
    tk = ("shape", "clean_us", "floor_nominal_us", "binding_nominal", "reference_bound_us", "gate1_sol_check", "gate2_nsys_vs_p1",
          "time_moved_detail", "floor_basis_routing")
    return dict(table=cfg["table"], kernels=kern, totals=[{k: t.get(k, "") for k in tk} for t in tots])


def check_final(side, fl):
    """the 5 shapes of the window-B final tables: every shared column of every kernel row must be identical"""
    fn = SIDES[side]
    path = REPO / f"dev/research/windowB_results_2026-10-31/final/decode_{fn}_numeric.csv"
    fin = [r for r in csv.DictReader(open(path)) if r["op_type"] == "kernel"]
    cols = [c for c in fl["kernels"][0] if c in fin[0]]
    diffs = []
    for r in fin:
        m = [x for x in fl["kernels"] if x["shape"] == r["shape"] and x["kernel"] == r["kernel"] and x["dur_us"] == r["dur_us"]]
        if len(m) != 1:
            diffs.append(dict(row=r["kernel"], shape=r["shape"], problem=f"{len(m)} matches"))
            continue
        diffs += [dict(row=r["kernel"], shape=r["shape"], col=c, mine=m[0][c], final=r[c]) for c in cols if m[0][c] != r[c]]
    return dict(file=fn, final_table=str(path.relative_to(REPO)), rows=len(fin), shapes=len({r["shape"] for r in fin}),
                cols=len(cols), columns=cols, diffs=diffs)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    tcases = ft.task_cases(REPO, "decode_layer")
    checks = []
    for side in SIDES:
        tr = side_trace(side, tcases)
        (DATA / f"trace_{side}.json").write_text(json.dumps(tr, indent=1))
        write_bridge(side, tr, tcases)
        fl = run_tt(side)
        (DATA / f"floors_{side}.json").write_text(json.dumps(fl, indent=1))
        checks.append(check_final(side, fl))
        n = sum(len(s["kernels"]) for s in tr["shapes"])
        print(f"{side} ({SIDES[side]}): {len(tr['shapes'])} shapes, {n} kernels, streams {tr['streams_in_db']}, "
              f"floor rows {len(fl['kernels'])}; vs final tables: {checks[-1]['rows']} rows x {checks[-1]['cols']} cols, "
              f"{len(checks[-1]['diffs'])} diffs", flush=True)
    (DATA / "check_final_tables.json").write_text(json.dumps(checks, indent=1))
    if any(c["diffs"] for c in checks):
        raise SystemExit("floor rows differ from the window-B final tables: see data/check_final_tables.json")


if __name__ == "__main__":
    main()
