#!/usr/bin/env python3
"""FT-1 P3 ncu node reports -> per-kernel PHASE rows (window B "Option 2": the phase split is taken at the desk).

  python3 dev/research/timing_table/tools/ft1_phase_split.py --res h200/results/ft1 [--problems decode,moe,attn] [--out DIR]

CPU only.  The only external call is `ncu -i REP ...` (an import of a finished report, no GPU).  Per problem it reads

  <res>/<p>/p3/ncu_node.ncu-rep      recorded with --set full --import-source yes --clock-control none --cache-control all
                                     --graph-profiling node --range per (ft1.sh `ncu_run ncu_node`)
  <res>/<p>/p3/plan_ncu_node.json    segments {seg, begin, end, side, idx, tag, T}  (ft1_drv.py `prof`; NOTE the file name: ft1.sh
                                     writes `plan_ncu_node.json`, ft1_report.ncu_side looks for `plan_node.json`, see HANDOFF)
  <res>/<p>/p3/pick.json             ft1_pick.py: `ranked`, `outside_top_n` (with `stem_profiled`)
  <res>/<p>/p2/nsys_<side>.sqlite + plan_<side>.json     the clean exclusive times (rule A), read with FT-1's own ft1_report.nsys_side

and does, for every (side, shape) segment of the plan:

  1. exports the SASS source page (`ncu -i REP --page source --print-source sass --csv`) and the raw page, with the LOCAL ncu
     (cached next to the output, re-exported when the report changes);
  2. maps result i of the report to (side, shape idx, kernel) the way FT-1 does: the `_ft1_marker` results (grid x = begin 1+seg /
     end 4097+seg) delimit the segments, the results between them are the profiled kernels of ONE replay in graph order
     (same logic as ft1_ncu.map_to_segments; cross-checked against it);
  3. matches those results, in order, to the kernels of the P2 replay of the same side and shape (greedy subsequence on the
     normalised kernel name; the P3 regex profiles every instance of a stem, so the ncu list is a subsequence of the nsys list);
  4. classifies the SASS with h200/spec/ft_phase/phase_attr.py (UNCHANGED: block_table / rows_for_block);
  5. phase_us = sample share x the kernel's P2 rule-A EXCLUSIVE time (same side, shape, kernel);
  6. writes, per problem and side, files the existing build_table readers take:
       <out>/<p>/<side>/phase_ft1_<p>_<side>_c1.csv   ft_phase format (+ columns side, idx, tag, nsys_pos, result_id, time_basis, reason)
       <out>/<p>/<side>/kernels_n.csv, gaps_n.csv, shapes_n.csv   the P2 split in the FT-2 format (the bridge for the `ft_nsys` kind)
       <out>/<p>/phase_split.json, phase_split.md             mapping diagnostics, warnings, the list of kernels WITHOUT phase data
     Every kernel of a profiled shape gets rows: a profiled kernel its phase rows, any other kernel ONE explicit
     `no phase data` row with the reason (pick.json outside_top_n with stem_profiled false, a result that did not match, no
     SourceCounters, zero samples).

LABEL of every row: "ncu-proportion x clean time (overlap not resolved)".  A share is not a time: NO per-phase time-to-gain
(the gain stays kernel-level); only stamps (ft1_stamp_phases.py) may carry a per-phase gain.

Exit codes: 0 done (no-data rows are normal), 1 inconsistent input (results vs SASS blocks, plan vs P2), 2 a report is missing.
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
REPO = PKG.parents[2]
SPEC = REPO / "h200" / "spec"
for _p in (SPEC / "ft_phase", SPEC / "ft1", PKG):
    sys.path.insert(0, str(_p))

import ft1_common as C          # noqa: E402  (FT-1's own: NCU_TOP_N, task rows)
import ft1_ncu as N             # noqa: E402  (map_to_segments, used as the cross-check)
import ft1_report as R          # noqa: E402  (nsys_side: the P2 exclusive times)
import ft1_trace as T           # noqa: E402
import phase_attr as PA         # noqa: E402  (the EXISTING classifier, unchanged)
from tt import roles            # noqa: E402
from tt.readers import ft       # noqa: E402

LABEL = "ncu-proportion x clean time (overlap not resolved)"
TIME_BASIS = "rule A exclusive (FT-1 P2, same side / shape / kernel)"
PROBLEM_NAME = {"decode": "decode_layer", "moe": "moe_w4a16", "attn": "attention_decode"}
NCU_DEFAULT = "/usr/local/cuda-13.4/bin/ncu"
SAMPLES_COL = "Warp Stall Sampling (All Samples)"
EXTRA_COLS = ["side", "idx", "tag", "nsys_pos", "result_id", "time_basis", "reason"]
COLS = PA.ROW_COLS + EXTRA_COLS
MARK = "_ft1_marker"


class Inconsistent(Exception):
    pass


# ------------------------------------------------------------------------------------------------ ncu import
def ncu_export(rep: Path, kind: str, cache: Path, ncu: str, force=False) -> Path:
    """`ncu -i rep` page export -> cached CSV (CPU).  kind: sass | raw."""
    cmd = {"sass": ["--page", "source", "--print-source", "sass", "--csv"],
           "raw": ["--csv", "--page", "raw", "--print-units", "base"]}[kind]
    cache.mkdir(parents=True, exist_ok=True)
    out, meta = cache / f"{rep.stem}.{kind}.csv", cache / f"{rep.stem}.{kind}.meta"
    st = rep.stat()
    sig = f"{st.st_size}:{int(st.st_mtime)}"      # keyed on the report (a new ncu: --force)
    if not force and out.exists() and meta.exists() and meta.read_text() == sig:
        return out
    with open(out, "w") as fh:
        pr = subprocess.run([ncu, "-i", str(rep)] + cmd, stdout=fh, stderr=subprocess.PIPE, text=True, timeout=3600)
    if pr.returncode != 0:
        out.unlink(missing_ok=True)
        raise Inconsistent(f"ncu -i {rep} {' '.join(cmd)} failed (rc {pr.returncode}): {pr.stderr[-300:]}")
    meta.write_text(sig)
    return out


def read_results(path) -> list:
    """raw page -> [{id, name, grid_x}] (units row skipped)"""
    out = []
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return out
    h = rows[0]
    ci, cn, cg = h.index("ID"), h.index("Kernel Name"), h.index("Grid Size")
    for r in rows[1:]:
        if len(r) != len(h) or r[ci] == "":
            continue
        g = re.match(r"\(?\s*(\d+)", r[cg])
        out.append(dict(id=int(r[ci]), name=r[cn], grid_x=int(g.group(1)) if g else None))
    return out


def map_results(results: list, plan: dict):
    """-> ([{result, seg, k}], incomplete segs): the results between a begin and its end marker, in order (ft1_ncu.map_to_segments)"""
    begin = {p["begin"]: p["seg"] for p in plan.get("segments", [])}
    end = {p["end"]: p["seg"] for p in plan.get("segments", [])}
    out, seg, k, seen_begin, seen_end = [], None, 0, set(), set()
    for r in results:
        if MARK in r["name"]:
            gx = r["grid_x"]
            if gx in begin:
                seg = begin[gx]
                seen_begin.add(seg)
            elif gx in end:
                seen_end.add(end[gx])
                seg = None
            k = 0
            continue
        if seg is not None:
            out.append(dict(result=r["id"], seg=seg, k=k))
            k += 1
    return out, sorted(seen_begin - seen_end)


def norm_key(name: str) -> str:
    """kernel name -> comparison key: casts / 'void' / anonymous-namespace removed, cut at the parameter list"""
    n = roles.normalize_name(name)
    n = re.sub(r"\s+", "", n)
    return n.split("(")[0]


def stem_of(name: str) -> str:
    return re.split(r"[<(]", norm_key(name), maxsplit=1)[0].split("::")[-1]


def match_in_order(ncu_names: list, nsys_names: list):
    """greedy subsequence match -> [nsys position | None] per ncu result, + how.  Exact normalised name first, then the FT-1 short
    name (ft1_trace.short: template ints of sk2, the function stem otherwise)."""
    out, cur = [], 0
    for nm in ncu_names:
        hit, how = None, "name"
        for j in range(cur, len(nsys_names)):
            if norm_key(nsys_names[j]) == norm_key(nm):
                hit = j
                break
        if hit is None:
            how = "short name"
            for j in range(cur, len(nsys_names)):
                if T.short(nsys_names[j]) == T.short(nm):
                    hit = j
                    break
        out.append((hit, how if hit is not None else "unmatched"))
        if hit is not None:
            cur = hit + 1
    return out


# ------------------------------------------------------------------------------------------------ rows
def nodata_row(ctx, reason):
    return {**ctx, "phase": "no phase data", "samples": 0, "sample_share": 0.0, "exec_warp_insts": 0, "exec_share": 0.0,
            "n_static_insts": 0, "phase_us": "", "kernel_clean_us": ctx.get("kernel_clean_us", ""), "top_stalls": "",
            "label": LABEL, "time_basis": TIME_BASIS, "reason": reason}


def phase_rows(block, ex_a_us, ctx):
    """one SASS block -> phase rows (phase_attr.block_table / rows_for_block, unchanged) or ONE no-data row"""
    hdr = block.get("hdr")
    if hdr is None or SAMPLES_COL not in hdr or not block["rows"]:
        return [nodata_row({**ctx, "kernel_clean_us": round(ex_a_us, 3)},
                           "report has no SourceCounters for this result (no warp-stall sampling columns: run without "
                           "--set full / --import-source yes?)")]
    tbl = PA.block_table(block)
    if not tbl or tbl["samples"] <= 0:
        return [nodata_row({**ctx, "kernel_clean_us": round(ex_a_us, 3)}, "SourceCounters present but 0 warp-stall samples")]
    rows = PA.rows_for_block(tbl, ex_a_us, ctx)
    for r in rows:
        r["label"], r["time_basis"], r["reason"] = LABEL, TIME_BASIS, ""
    return rows


def short_kernel(name):
    return T.short(name)


def outside_reason(pick, side, idx, name):
    """-> (reason, kind) for a P2 kernel with no matched ncu result, from pick.json"""
    sh = short_kernel(name)
    for x in (pick or {}).get("outside_top_n", []):
        if x["side"] == side and x["idx"] == idx and x["kernel"] == sh:
            if x.get("stem_profiled"):
                return (f"pick.json: outside the top-{C.NCU_TOP_N} (excess {x['excess_us']} us) but its stem IS profiled; "
                        "no ncu result matched it (ncu run incomplete or killed?)"), "unexpected"
            return (f"pick.json: outside the top-{C.NCU_TOP_N} by excess (excess {x['excess_us']} us), stem not profiled: "
                    "no ncu result exists"), "outside_top_n"
    for x in (pick or {}).get("ranked", []):
        if x["side"] == side and x["idx"] == idx and x["kernel"] == sh:
            return ("pick.json: in the top-N (would be profiled) but no ncu result matched it "
                    "(ncu run incomplete, timeout or kernel renamed)"), "unexpected"
    return "no ncu result matched this kernel and pick.json does not list it for this shape", "unlisted"


# ------------------------------------------------------------------------------------------------ bridge (FT-2 format of the P2 split)
def write_bridge(d: Path, problem: str, side_stats: dict, tcases: list):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "kernels_n.csv", "w", newline="") as fk, open(d / "gaps_n.csv", "w", newline="") as fg, \
            open(d / "shapes_n.csv", "w", newline="") as fs:
        wk = csv.writer(fk)
        wk.writerow(["shape_idx", "shape", "weight", "ordinal", "kernel", "dur_us", "dur_p10", "dur_p90", "excl_us", "overlap_us",
                     "start_us", "exclb_us"])
        wg = csv.writer(fg)
        wg.writerow(["shape_idx", "shape", "before_ordinal", "after_ordinal", "before", "after", "gap_us", "n_present"])
        ws = csv.writer(fs)
        ws.writerow(["shape_idx", "shape", "weight", "n", "n_odd", "n_kernels", "span_us", "span_p10", "span_p90", "head_us"])
        for i, st in sorted(side_stats.items()):
            tc = tcases[i]
            for k in st["kernels"]:
                wk.writerow([i, tc["label"], tc["weight"], k["pos"], k["name"], f"{k['dur']:.3f}", "", "", f"{k['exA']:.3f}",
                             f"{k['ovl']:.3f}", f"{k['start']:.3f}", f"{k['exB']:.3f}"])
                if k["gap"] > 0 and k["pos"] > 0:
                    prev = st["kernels"][k["pos"] - 1]["name"]
                    wg.writerow([i, tc["label"], k["pos"] - 1, k["pos"], prev, k["name"], f"{k['gap']:.3f}", st["used"]])
            ws.writerow([i, tc["label"], tc["weight"], st["used"], st["dropped"], len(st["kernels"]), f"{st['span_us']:.3f}",
                         f"{st['span_p10']:.3f}", "", ""])


# ------------------------------------------------------------------------------------------------ one problem
def run_problem(pkey, res: Path, out: Path, ncu=NCU_DEFAULT, force=False, sass_csv=None, raw_csv=None, log=print):
    d = res / pkey
    p3, p2 = d / "p3", d / "p2"
    rep, planf = p3 / "ncu_node.ncu-rep", p3 / "plan_ncu_node.json"
    if not planf.exists() or (not rep.exists() and not (sass_csv and raw_csv)):
        log(f"PHASE DATA MISSING: {pkey} ({'plan_ncu_node.json' if not planf.exists() else 'ncu_node.ncu-rep'} not found in {p3})")
        return 2
    plan = json.loads(planf.read_text())
    pick = json.loads((p3 / "pick.json").read_text()) if (p3 / "pick.json").exists() else None
    cache = out / pkey / "_ncu_cache"
    sass = Path(sass_csv) if sass_csv else ncu_export(rep, "sass", cache, ncu, force)
    raw = Path(raw_csv) if raw_csv else ncu_export(rep, "raw", cache, ncu, force)
    results = read_results(raw)
    blocks = PA.read_blocks(sass)
    warnings = []
    # --- results <-> SASS blocks: one block per result, in the same order (MEASURED on c7 node_none: 21 / 21; s8d sec: 12 / 12)
    if len(blocks) != len(results):
        raise Inconsistent(f"{pkey}: {len(results)} results in the raw page but {len(blocks)} SASS blocks in the source page")
    for r, b in zip(results, blocks):
        if b["name"] != "?" and stem_of(b["name"]) != stem_of(r["name"]):
            raise Inconsistent(f"{pkey}: result {r['id']} is {r['name'][:60]!r} in the raw page but {b['name'][:60]!r} in the SASS page")
    mapped, incomplete = map_results(results, plan)
    chk = [(s, k) for s, k, _ in N.map_to_segments(N.read_raw(raw), plan)]
    if chk != [(m["seg"], m["k"]) for m in mapped]:
        raise Inconsistent(f"{pkey}: the segment mapping differs from ft1_ncu.map_to_segments")
    for s in incomplete:
        warnings.append(f"segment {s}: begin marker without an end marker (profiling run cut short?); its kernels are used as found")
    seg_of = {p["seg"]: p for p in plan["segments"]}
    tcases = ft.task_cases(REPO, PROBLEM_NAME[pkey])
    by_seg = {}
    for m in mapped:
        by_seg.setdefault(m["seg"], []).append(m)
    sides = sorted({p["side"] for p in plan["segments"]})
    summary = {"problem": pkey, "report": str(rep), "n_results": len(results), "n_blocks": len(blocks), "sides": {}, "warnings": warnings,
               "modules": {n: hashlib.md5(Path(m.__file__).read_bytes()).hexdigest() for n, m in (("phase_attr", PA), ("ft1_trace", T), ("ft1_ncu", N))}}
    nodata_all = []
    for side in sides:
        ns = R.nsys_side(p2, side)
        rows, side_stats, srep = [], {}, {}
        for p in sorted((p for p in plan["segments"] if p["side"] == side), key=lambda p: p["seg"]):
            idx, tag = p["idx"], p["tag"]
            tc = tcases[idx]
            if tc["text"] and C.shape_tag(C.scored(pkey)[idx]) != tag:
                raise Inconsistent(f"{pkey}: plan tag {tag} != TASK.md row {idx}")
            st = ns.get(idx)
            if not st:
                warnings.append(f"{side} {tag}: no P2 split (nsys_{side}.sqlite / plan_{side}.json missing or empty): the shape is skipped, no clean time")
                continue
            side_stats[idx] = st
            res_here = by_seg.get(p["seg"], [])
            nsys_names = st["names"]
            mt = match_in_order([blocks[m["result"]]["name"] if blocks[m["result"]]["name"] != "?" else results[m["result"]]["name"]
                                 for m in res_here], nsys_names)
            at = {}
            for m, (j, how) in zip(res_here, mt):
                if j is None:
                    warnings.append(f"{side} {tag}: ncu result {m['result']} ({short_kernel(results[m['result']]['name'])}) matches no P2 kernel")
                else:
                    at[j] = (m, how)
            n_data = 0
            for j, k in enumerate(st["kernels"]):
                ctx = dict(problem=pkey, shape=tc["label"], ordinal=j, kernel=k["name"], side=side, idx=idx, tag=tag, nsys_pos=j,
                           result_id="")
                if j in at:
                    m, how = at[j]
                    ctx["result_id"] = m["result"]
                    rws = phase_rows(blocks[m["result"]], k["exA"], ctx)
                    if how != "name":
                        warnings.append(f"{side} {tag} pos {j}: matched to ncu result {m['result']} by {how}")
                else:
                    reason, kind = outside_reason(pick, side, idx, k["name"])
                    if kind in ("unexpected", "unlisted"):
                        warnings.append(f"{side} {tag} pos {j} {short_kernel(k['name'])}: {reason}")
                    rws = [nodata_row({**ctx, "kernel_clean_us": round(k["exA"], 3)}, reason)]
                if rws[0]["phase"] == "no phase data":
                    nodata_all.append(dict(side=side, tag=tag, pos=j, kernel=short_kernel(k["name"]), excl_a_us=round(k["exA"], 3),
                                           reason=rws[0]["reason"]))
                else:
                    n_data += 1
                rows += rws
            srep[tag] = dict(idx=idx, kernels=len(st["kernels"]), with_phase_data=n_data, results=len(res_here),
                             p2_replays=st["used"], p2_dropped=st["dropped"], span_us=round(st["span_us"], 3))
        sd = out / pkey / side
        sd.mkdir(parents=True, exist_ok=True)
        with open(sd / f"phase_ft1_{pkey}_{side}_c1.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)
        write_bridge(sd, pkey, side_stats, tcases)
        summary["sides"][side] = srep
    summary["no_phase_data"] = nodata_all
    (out / pkey / "phase_split.json").write_text(json.dumps(summary, indent=1))
    (out / pkey / "phase_split.md").write_text(report_md(summary, out / pkey))
    nrows = sum(len(v) for v in summary["sides"].values())
    log(f"{pkey}: {len(results)} ncu results -> {nrows} (side, shape) segments, {len(nodata_all)} kernel rows WITHOUT phase data, "
        f"{len(warnings)} warning(s); wrote {out / pkey}")
    for w in warnings[:12]:
        log(f"   WARN {w}")
    return 0


def report_md(s, d: Path) -> str:
    L = [f"# FT-1 P3 phase split: {s['problem']}", "",
         f"Label of every row: **{LABEL}**. phase us = ncu sample share x the kernel's P2 rule-A exclusive time (same side, shape, kernel); "
         "no per-phase time-to-gain (gain: kernel-level only).", "",
         f"report `{s['report']}`: {s['n_results']} results, {s['n_blocks']} SASS blocks. Module md5: " +
         ", ".join(f"{k} {v[:8]}" for k, v in s["modules"].items()), ""]
    for side, sh in s["sides"].items():
        L += [f"## side {side}", "", "| shape | kernels in P2 | with phase data | ncu results | P2 replays used / dropped | P2 span us |", "|---|---|---|---|---|---|"]
        for tag, v in sh.items():
            L.append(f"| {tag} (idx {v['idx']}) | {v['kernels']} | {v['with_phase_data']} | {v['results']} | {v['p2_replays']} / {v['p2_dropped']} | {v['span_us']} |")
        L.append("")
    L += ["## Kernels WITHOUT phase data", ""]
    L += [f"- {x['side']} {x['tag']} pos {x['pos']} `{x['kernel']}` ({x['excl_a_us']} us): {x['reason']}" for x in s["no_phase_data"]] or ["- none"]
    L += ["", "## Warnings", ""] + ([f"- {w}" for w in s["warnings"]] or ["- none"])
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--res", default=str(C.RESULTS), help="FT-1 results root (h200/results/ft1)")
    ap.add_argument("--problems", default="decode,moe,attn")
    ap.add_argument("--out", default=None, help="default: <res>/phase_split")
    ap.add_argument("--ncu", default=NCU_DEFAULT)
    ap.add_argument("--force", action="store_true", help="re-export the ncu pages")
    ap.add_argument("--sass-csv", default=None, help="(one problem) use this SASS export instead of the report")
    ap.add_argument("--raw-csv", default=None, help="(one problem) use this raw-page export instead of the report")
    a = ap.parse_args(argv)
    res = Path(a.res)
    out = Path(a.out) if a.out else res / "phase_split"
    rc = 0
    for p in [x for x in a.problems.split(",") if x]:
        try:
            rc = max(rc, run_problem(p, res, out, a.ncu, a.force, a.sass_csv, a.raw_csv))
        except Inconsistent as e:
            print(f"{p}: INCONSISTENT: {e}", file=sys.stderr)
            rc = max(rc, 1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
