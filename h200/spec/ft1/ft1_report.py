#!/usr/bin/env python3
"""FT-1 report (CPU): one CSV + report.md + summary.json per problem from whatever passes exist (resumable: a missing
pass leaves its columns 'not measured').

  python3 h200/spec/ft1/ft1_report.py <decode|moe|attn> [--res h200/results/ft1]

Reads <res>/<p>/: p1/time_main.json (+ SGLang, checks), p1/time_aa.json (A/A process), p1/time_nopoll.json (poller OFF),
p1/stamps_s10|stamps_s9/ (decode stamp npz), p1/stp_*.json (MoE STP), p2/nsys_<side>.sqlite + plan_<side>.json,
p2/gm.sqlite + plan_gm.json, p3/ncu_node.csv + plan_node.json, p3/ncu_base.csv + plan_base.json, p3/ncu_graph.csv +
plan_graph.json, clk_*.csv (P4), ../p0/capability.json.

Columns: problem, file, shape, idx, item, role, kind (total / busy / PDL-wait / gap / role / phase / unassigned), clean_us,
nsys_us, nsys_ruleB_us, floor_sol_us, floor_actual_us, excess_us, excess_basis, sglang_us, score_pct_per_us,
pct_if_removed, time_shift_us, why_hypothesis, falsifier_test, mechanism, evidence.
- clean_us: P1 (graph replay, read-only flush, judge-like gate) medians minus the replay overhead for totals; stamp
  numbers (stamped lab build, A/A stated) for kernels / phases; 'not measured' otherwise (never 0).
- nsys_us: rule A exclusive (overlap credited to the predecessor); nsys_ruleB_us: rule B (to the successor).
- floor_sol_us on role / total rows only (ft1_floors.py); the role floors sum to the judge SOL (GATE_FLOOR, 1 %).
- excess_us = clean_us - floor (totals) or nsys rule A - floor (roles); excess_basis says which.
- score_pct_per_us = 100 x weight / (n_loads x L_load) with L_load from P1 (the file's own times); pct_if_removed =
  excess x that.
- time_shift_us (decode, stack10 rows): stack10 - v2bw4 at the same shape and item (P1 paired median for totals,
  nsys rule A otherwise).
GATES (pre-registered, README.md): GATE_FLOOR |sum(role floors) - judge SOL| / SOL <= 1 %; GATE_NSYS |nsys span -
clean| / clean <= 3 % else the shape's split is flagged 'split distorted'; A/A |main - aa| per shape and the poller-off
delta are reported against the judge noise band (decode 1 %, MoE 2 %, attention 2 %).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

import ft1_common as C
import ft1_floors as F
import ft1_gpumetrics as GM
import ft1_ncu as N
import ft1_smi as S
import ft1_stamps as ST
import ft1_trace as T
import ft1_why as W

NM = "not measured"
NOISE = {"decode": 1.0, "moe": 2.0, "attn": 2.0}
COLS = ["problem", "file", "shape", "idx", "item", "role", "kind", "clean_us", "nsys_us", "nsys_ruleB_us", "floor_sol_us",
        "floor_actual_us", "excess_us", "excess_basis", "sglang_us", "score_pct_per_us", "pct_if_removed", "time_shift_us",
        "why_hypothesis", "falsifier_test", "mechanism", "evidence"]


def r2(x):
    return round(x, 3) if isinstance(x, (int, float)) else x


def jload(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def nsys_side(d: Path, side: str):
    """{idx: segment_stats + names} for one side from p2/nsys_<side>.sqlite (or _cuda_gpu_trace.csv)"""
    plan = jload(d / f"plan_{side}.json")
    if plan is None:
        return {}
    db, cs = d / f"nsys_{side}.sqlite", d / f"nsys_{side}_cuda_gpu_trace.csv"
    rows = T.read_sqlite(db) if db.exists() else T.read_trace(cs) if cs.exists() else None
    if rows is None:
        return {}
    segs = T.split_segments(rows, plan["segments"])
    out = {}
    for p in plan["segments"]:
        s = T.segment_stats(segs.get(p["seg"], []))
        if s:
            s["T"] = p["T"]
            s["reps_abs"] = segs.get(p["seg"], [])
            out[p["idx"]] = s
    return out


def gm_side(d: Path):
    """{(side, idx): {(short, occ): metrics}} from p2/gm.sqlite (nsys --gpu-metrics-devices, 100 kHz)"""
    plan, db = jload(d / "plan_gm.json"), d / "gm.sqlite"
    if plan is None or not db.exists():
        return {}
    series, _ = GM.load(db)
    if not series:
        return {}
    segs = T.split_segments(T.read_sqlite(db), plan["segments"])
    out = {}
    for p in plan["segments"]:
        reps = segs.get(p["seg"], [])
        st_ = T.segment_stats(reps)
        if not st_:
            continue
        use = [r for r in reps if [k[2] for k in r] == st_["names"]]
        occ, dd = {}, {}
        for k in GM.per_kernel(series, use, 1e4):
            sn = T.short(k["name"])
            o = occ.get(sn, 0)
            occ[sn] = o + 1
            dd[(sn, o)] = k
        out[(p["side"], p["idx"])] = dd
    return out


def gm_text(k):
    if not k:
        return ""
    f = [f"{lab} {k[m]:.0f}%" for m, lab in (("dram_rd_pct", "DRAM rd"), ("dram_wr_pct", "DRAM wr"), ("sm_active_pct", "SMs active"),
                                              ("sm_issue_pct", "issue"), ("tensor_pct", "tensor")) if k.get(m) is not None]
    return ("in-context (nsys gpu-metrics, " + str(k.get("n", 0)) + " samples): " + ", ".join(f) + " [mechanism, not cause]") if f else ""


def ncu_side(d: Path, name: str, side: str):
    """{idx: [(short name, occurrence, metrics)]} for one side from p3/ncu_<name>.csv"""
    plan, f = jload(d / f"plan_{name}.json"), d / f"ncu_{name}.csv"
    if plan is None or not f.exists():
        return {}
    seg2 = {p["seg"]: p for p in plan["segments"]}
    out = {}
    for seg, k, m in N.map_to_segments(N.read_raw(f), plan):
        p = seg2.get(seg)
        if not p or p["side"] != side:
            continue
        lst = out.setdefault(p["idx"], [])
        sn = T.short(m["name"])
        occ = sum(1 for x in lst if x[0] == sn)
        lst.append((sn, occ, m))
    return out


def build(pkey: str, res: Path):
    d = res / pkey
    cases = C.judge_cases(pkey)
    files = {f["role"]: f for f in C.files(pkey)}
    p1 = {k: jload(d / "p1" / f"time_{k}.json") for k in ("main", "aa", "nopoll")}
    main = p1["main"]
    clean = {}   # (side, idx) -> median - ov
    for k, r in p1.items():
        if not r:
            continue
        ov = r["overhead"]["overhead_ns"] / 1e3
        for i, row in r["shapes"].items():
            for s, v in row["sides"].items():
                if "median_us" in v:
                    clean.setdefault(k, {})[(s, int(i))] = v["median_us"] - ov
    # score conversion per side from P1 main (fallback: the judge medians, labelled)
    score, score_src = {}, {}
    for s in files:
        t = {c["idx"]: clean.get("main", {}).get((s, c["idx"])) for c in cases}
        if all(v is not None for v in t.values()):
            score[s], score_src[s] = C.score_pct_per_us(cases, t), "P1 main"
        elif "_judge_median_ns" in cases[0]:
            score[s] = C.score_pct_per_us(cases, {c["idx"]: c["_judge_median_ns"] / 1e3 for c in cases})
            score_src[s] = "judge medians (board run; P1 missing)"
    # stamps
    stamps, stamp_src = {}, None
    if pkey == "decode":
        for nm in ("stamps_s10", "stamps_s9"):
            if (d / "p1" / nm).exists():
                stamps = ST.decode_dir(d / "p1" / nm)
                stamp_src = nm
                break
    stp = ST.moe_stp(sorted((d / "p1").glob("stp_*.json"))) if pkey == "moe" and (d / "p1").exists() else {}
    # nsys + ncu
    ns = {s: nsys_side(d / "p2", s) for s in list(files) + ["sglang"]}
    nc = {s: ncu_side(d / "p3", "node", s) for s in files}
    gm = gm_side(d / "p2")
    rows, gates = [], {"floor": [], "nsys": [], "aa": [], "nopoll": []}
    for c in cases:
        i, tag, w = c["idx"], C.shape_tag(c), c["weight"]
        bs = F.backsolve(pkey, c, c["_judge_sol_ns"]) if "_judge_sol_ns" in c else F.backsolve(pkey, c, c["_floor_us"] * 1e3)
        comps = F.components(pkey, c, bs["router_load"], bs["router_distinct"])
        sol = c.get("_judge_sol_ns", c["_floor_us"] * 1e3) / 1e3
        for s, f in files.items():
            lab = f["label"]
            sc = score.get(s, {}).get(i)
            routing = (main or {}).get("shapes", {}).get(str(i), {}).get("sides", {}).get(s, {}).get("routing") if main else None
            acomps = F.components(pkey, c, routing["routes"], routing["distinct"], share=1.0) if routing else None
            nss = ns.get(s, {}).get(i)
            base = dict(problem=pkey, file=lab, shape=tag, idx=i)
            # ---- total
            cl = clean.get("main", {}).get((s, i))
            sg = clean.get("main", {}).get(("sglang", i))
            shift = None
            if s == "cand" and main:
                shift = main["shapes"].get(str(i), {}).get("paired_cand_minus_board_us")
            ev = []
            for k in ("aa", "nopoll"):
                o = clean.get(k, {}).get((s, i))
                if cl is not None and o is not None:
                    dlt = 100 * (o - cl) / cl
                    gates[k].append((lab, tag, round(dlt, 2)))
                    ev.append(f"{k} {dlt:+.2f}%")
            nsys_flag = ""
            if nss and cl:
                dn = 100 * (nss["span_us"] - cl) / cl
                ok = abs(dn) <= 3.0
                gates["nsys"].append((lab, tag, round(dn, 2), ok))
                nsys_flag = "" if ok else "split distorted"
                ev.append(f"nsys span vs clean {dn:+.1f}%{'' if ok else ' SPLIT DISTORTED'}")
            chk = (main or {}).get("shapes", {}).get(str(i), {}).get("sides", {}).get(s, {}).get("check")
            if chk:
                ev.append("ref check " + ("OK" if chk["ok"] else "FAIL"))
            hyp = f"judge median {c['_judge_median_ns'] / 1e3:.2f} us (board run)" if "_judge_median_ns" in c and s == "board" else ""
            rows.append({**base, "item": "TOTAL", "role": "total", "kind": "total", "clean_us": r2(cl) if cl is not None else NM,
                         "nsys_us": r2(nss["span_us"]) if nss else NM, "nsys_ruleB_us": r2(nss["span_us"]) if nss else NM,
                         "floor_sol_us": r2(sol), "floor_actual_us": r2(sum(F.comp_floors_us(acomps).values())) if acomps else NM,
                         "excess_us": r2(cl - sol) if cl is not None else NM, "excess_basis": "clean (P1)",
                         "sglang_us": r2(sg) if sg is not None else NM, "score_pct_per_us": r2(sc),
                         "pct_if_removed": r2((cl - sol) * sc) if cl is not None and sc else "",
                         "time_shift_us": r2(shift) if shift is not None else "", "why_hypothesis": hyp,
                         "falsifier_test": "", "mechanism": nsys_flag,
                         "evidence": f"regime {bs['regime']}, back-solved router_distinct {bs['router_distinct']:.2f}"
                                     f"{', routing ' + json.dumps(routing) if routing else ''}; score {score_src.get(s, '-')}; "
                                     + "; ".join(ev)})
            # ---- kernels (nsys)
            if not nss:
                rf = F.role_floors_us(pkey, comps)
                gates["floor"].append((lab, tag, round(100 * (sum(rf.values()) - sol) / sol, 4)))
                for r, v in rf.items():
                    hy, fa = W.why(pkey, r)
                    rows.append({**base, "item": r, "role": r, "kind": "role", "clean_us": NM, "nsys_us": NM, "nsys_ruleB_us": NM,
                                 "floor_sol_us": r2(v), "floor_actual_us": NM, "excess_us": NM, "excess_basis": "-",
                                 "sglang_us": NM, "score_pct_per_us": r2(sc), "pct_if_removed": "", "time_shift_us": "",
                                 "why_hypothesis": hy, "falsifier_test": fa, "mechanism": "", "evidence": "no nsys pass"})
                continue
            rl = T.roles(pkey, nss["names"], nss["T"])
            stp_k = stamps.get({v: k for k, v in C.STAMP_SHAPES_DECODE.items()}.get(i, ""), {}) if pkey == "decode" else {}
            use_stamp = pkey == "decode" and stp_k and (s == "cand")
            ncl = nc.get(s, {}).get(i, [])
            occ_seen = {}
            bnss = ns.get("board", {}).get(i) if s == "cand" else None
            brl = T.roles(pkey, bnss["names"], bnss["T"]) if bnss else None
            for k, r in zip(nss["kernels"], rl):
                sn = T.short(k["name"])
                o = occ_seen.get(sn, 0)
                occ_seen[sn] = o + 1
                mech = next((N.mechanism(m) for a_, b_, m in ncl if a_ == sn and b_ == o), "")
                gt = gm_text(gm.get((s, i), {}).get((sn, o)))
                mech = " | ".join(x for x in (mech, gt) if x)
                st_k = stp_k.get("kernels", {}).get(r) if use_stamp else None
                ts = ""
                if bnss:   # same role + occurrence in the board file
                    occ_r = sum(1 for x in rl[:k["pos"]] if x == r)
                    bpos = [j for j, x in enumerate(brl) if x == r]
                    if occ_r < len(bpos):
                        ts = r2(k["exA"] - bnss["kernels"][bpos[occ_r]]["exA"])
                hy, fa = W.why(pkey, r)
                sev = f"{stamp_src} (stamped lab build; stamp A/A {stp_k['t_stamp_us'] - stp_k['t_nostamp_us']:+.2f} us)" if st_k else ""
                rows.append({**base, "item": sn, "role": r, "kind": "busy",
                             "clean_us": r2(st_k["work"]) if st_k and st_k.get("work") is not None else NM,
                             "nsys_us": r2(k["exA"]), "nsys_ruleB_us": r2(k["exB"]), "floor_sol_us": f"see role {r}",
                             "floor_actual_us": "", "excess_us": "", "excess_basis": "", "sglang_us": "",
                             "score_pct_per_us": r2(sc), "pct_if_removed": "", "time_shift_us": ts,
                             "why_hypothesis": hy, "falsifier_test": fa, "mechanism": mech,
                             "evidence": f"nsys {nss['used']} replays (dropped {nss['dropped']}), dur {k['dur']:.2f} us; " + sev})
                rows.append({**base, "item": sn, "role": r, "kind": "PDL-wait",
                             "clean_us": r2(st_k["wait"]) if st_k and st_k.get("wait") is not None else NM,
                             "nsys_us": r2(k["ovl"]), "nsys_ruleB_us": "", "floor_sol_us": "", "floor_actual_us": "",
                             "excess_us": "", "excess_basis": "", "sglang_us": "", "score_pct_per_us": r2(sc),
                             "pct_if_removed": "", "time_shift_us": "", "why_hypothesis": "", "falsifier_test": "",
                             "mechanism": "nsys_us = overlap with the predecessor (pre-wait window), not the wait itself",
                             "evidence": (sev + f"; tail {st_k['tail']:.2f} us") if st_k else "no stamps for this kernel / file / shape"})
                if k["gap"] > 0.05:
                    hy, fa = W.why(pkey, "gap")
                    rows.append({**base, "item": f"gap before {sn}", "role": "gap", "kind": "gap", "clean_us": NM,
                                 "nsys_us": r2(k["gap"]), "nsys_ruleB_us": r2(k["gap"]), "floor_sol_us": 0.0,
                                 "floor_actual_us": 0.0, "excess_us": r2(k["gap"]), "excess_basis": "nsys",
                                 "sglang_us": "", "score_pct_per_us": r2(sc), "pct_if_removed": r2(k["gap"] * sc) if sc else "",
                                 "time_shift_us": "", "why_hypothesis": hy, "falsifier_test": fa, "mechanism": "", "evidence": ""})
            # ---- roles
            present = list(dict.fromkeys(rl))
            rf = F.role_floors_us(pkey, comps, [r for r in present if r not in ("other",)])
            ra = F.role_floors_us(pkey, acomps, [r for r in present if r not in ("other",)]) if acomps else {}
            gates["floor"].append((lab, tag, round(100 * (sum(rf.values()) - sol) / sol, 4)))
            sgl = ns.get("sglang", {}).get(i)
            sgl_role = {}
            if sgl:
                for k, r in zip(sgl["kernels"], T.roles(pkey, sgl["names"], sgl["T"], side="sglang")):
                    sgl_role[r] = sgl_role.get(r, 0.0) + k["exA"]
            for r in list(present) + [x for x in rf if x.startswith("unassigned")]:
                ks = [k for k, x in zip(nss["kernels"], rl) if x == r]
                t = sum(k["exA"] for k in ks)
                tb = sum(k["exB"] for k in ks)
                fl = rf.get(r)
                hy, fa = W.why(pkey, r)
                sgv = sgl_role.get({"moe": "experts"}.get(r, r)) if r in ("experts", "attention", "moe") else None
                ts = ""
                if bnss:
                    bt = sum(k["exA"] for k, x in zip(bnss["kernels"], brl) if x == r)
                    ts = r2(t - bt)
                rows.append({**base, "item": r, "role": r, "kind": "unassigned" if r.startswith("unassigned") else "role",
                             "clean_us": NM, "nsys_us": r2(t), "nsys_ruleB_us": r2(tb), "floor_sol_us": r2(fl) if fl is not None else "",
                             "floor_actual_us": r2(ra.get(r)) if ra.get(r) is not None else NM,
                             "excess_us": r2(t - fl) if fl is not None and not r.startswith("unassigned") else "",
                             "excess_basis": "nsys rule A" if not r.startswith("unassigned") else "floor without a kernel",
                             "sglang_us": r2(sgv) if sgv is not None else ("" if sgl else NM), "score_pct_per_us": r2(sc),
                             "pct_if_removed": r2((t - fl) * sc) if fl is not None and sc and not r.startswith("unassigned") else "",
                             "time_shift_us": ts,
                             "why_hypothesis": hy, "falsifier_test": fa, "mechanism": "",
                             "evidence": f"{len(ks)} kernel(s)" + ("; SGLang role sums from its own nsys" if sgl else "")})
            gsum = sum(k["gap"] for k in nss["kernels"])
            rows.append({**base, "item": "all gaps", "role": "gap", "kind": "role", "clean_us": NM, "nsys_us": r2(gsum),
                         "nsys_ruleB_us": r2(gsum), "floor_sol_us": 0.0, "floor_actual_us": 0.0, "excess_us": r2(gsum),
                         "excess_basis": "nsys", "sglang_us": "", "score_pct_per_us": r2(sc),
                         "pct_if_removed": r2(gsum * sc) if sc else "", "time_shift_us": "", "why_hypothesis": "",
                         "falsifier_test": "", "mechanism": "", "evidence": ""})
            # ---- MoE STP phases
            if pkey == "moe" and c["bs"] in stp:
                sp = stp[c["bs"]]
                for labp, v in sp["chain"]:
                    rows.append({**base, "item": labp, "role": "moe", "kind": "phase", "clean_us": r2(v) if v is not None else NM,
                                 "nsys_us": "", "nsys_ruleB_us": "", "floor_sol_us": "", "floor_actual_us": "", "excess_us": "",
                                 "excess_basis": "", "sglang_us": "", "score_pct_per_us": r2(sc), "pct_if_removed": "",
                                 "time_shift_us": "", "why_hypothesis": "", "falsifier_test": "",
                                 "mechanism": f"pure weight stream V3 {sp['V3_stream_us']:.2f} us vs V1n {sp['V1n_us']:.2f} us; "
                                              f"spin sum {sp['spin_sum_us']}; A / B stream-bound {sp['a_stream_bound']} / {sp['b_stream_bound']}",
                                 "evidence": f"STP V1s (c1b + write-only stamps; A/A V1s-V1n {sp['aa_V1s_minus_V1n_us']:+.2f} us), {sp['procs']} process(es)"})
    return rows, gates, {"score_src": score_src, "stamp_src": stamp_src, "p1": {k: bool(v) for k, v in p1.items()},
                         "nsys": {s: sorted(v) for s, v in ns.items()}, "ncu_node": {s: sorted(v) for s, v in nc.items()}}


def clocks(d: Path):
    out = {}
    for f in sorted(d.rglob("clk_*.csv")):
        out[str(f.relative_to(d))] = S.summary(S.read(f))
    return out


def report_md(pkey, rows, gates, meta, clk, cap):
    L = [f"# FT-1 {pkey}: where the time goes (generated by ft1_report.py)", ""]
    L.append(f"Passes found: P1 {meta['p1']}, nsys {meta['nsys']}, ncu node {meta['ncu_node']}; stamps {meta['stamp_src']}; "
             f"score from {meta['score_src']}.")
    if cap:
        L.append(f"P0 capability: {json.dumps(cap)}")
    L += ["", "## Gates", ""]
    fb = [g for g in gates["floor"] if abs(g[2]) > 1.0]
    L.append(f"- GATE_FLOOR (role floors sum to the judge SOL within 1 %): {'PASS' if not fb else 'FAIL ' + str(fb)} "
             f"({len(gates['floor'])} shape x file rows, max |dev| {max([abs(g[2]) for g in gates['floor']] or [0]):.4f} %)")
    nb = [g for g in gates["nsys"] if not g[3]]
    L.append(f"- GATE_NSYS (nsys span within 3 % of clean): {len(gates['nsys']) - len(nb)} / {len(gates['nsys'])} pass; "
             f"split distorted: {nb}")
    for k in ("aa", "nopoll"):
        if gates[k]:
            big = [g for g in gates[k] if abs(g[2]) > NOISE[pkey]]
            L.append(f"- {k} (second process {'A/A' if k == 'aa' else 'with the nvidia-smi poller OFF'}) vs main, % per shape: "
                     f"max |d| {max(abs(g[2]) for g in gates[k]):.2f} % (noise band {NOISE[pkey]} %); above the band: {big}")
    L += ["", "## Clocks (P4: nvidia-smi 100 ms; busy = util >= 50 %)", "", "| log | busy n | SM median | SM min | SwPowerCap frac | perturbed | active n | active SM median |",
          "|---|---|---|---|---|---|---|---|"]
    for k, v in clk.items():
        L.append(f"| {k} | {v.get('busy')} | {v.get('sm_median', '-')} | {v.get('sm_min', '-')} | {r2(v.get('sw_power_cap_frac', '-'))} | "
                 f"{v.get('clock_perturbed', '-')} | {v.get('active')} | {v.get('active_sm_median', '-')} |")
    L += ["", "## Biggest losses (role rows by % of the problem score if the excess went to 0; nsys rule A)", "",
          "| file | shape | role | nsys us | floor us | excess us | %/us | % if removed | shift vs board | why (hypothesis) |", "|---|---|---|---|---|---|---|---|---|---|"]
    rr = [r for r in rows if r["kind"] in ("role", "unassigned") and isinstance(r["pct_if_removed"], float)]
    for r in sorted(rr, key=lambda r: -r["pct_if_removed"])[:25]:
        L.append(f"| {r['file']} | {r['shape']} | {r['role']} | {r['nsys_us']} | {r['floor_sol_us']} | {r['excess_us']} | "
                 f"{r['score_pct_per_us']} | {r['pct_if_removed']} | {r['time_shift_us']} | {r['why_hypothesis'][:90]} |")
    L += ["", "## Totals per shape", "", "| file | shape | clean us | nsys span | SOL | excess | SGLang | %/us | shift | notes |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["kind"] == "total":
            L.append(f"| {r['file']} | {r['shape']} | {r['clean_us']} | {r['nsys_us']} | {r['floor_sol_us']} | {r['excess_us']} | "
                     f"{r['sglang_us']} | {r['score_pct_per_us']} | {r['time_shift_us']} | {r['mechanism']} {r['evidence'][-80:]} |")
    L += ["", "Rules: clean_us is the only time; nsys / ncu / stamps split it (nsys rule A and B both shown); every 'why' is a",
          "hypothesis and every ncu line is 'mechanism, not cause' until the named falsifier runs. ncu node rows are",
          "standalone node replays (durations are not timing)."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem", choices=list(C.PROBLEMS))
    ap.add_argument("--res", default=str(C.RESULTS))
    a = ap.parse_args()
    res = Path(a.res)
    rows, gates, meta = build(a.problem, res)
    d = res / a.problem
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"ft1_{a.problem}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLS)
        wr.writeheader()
        wr.writerows(rows)
    clk = clocks(d)
    cap = jload(res / "p0" / "capability.json")
    (d / "report.md").write_text(report_md(a.problem, rows, gates, meta, clk, cap))
    (d / "summary.json").write_text(json.dumps({"gates": gates, "meta": meta, "clocks": clk}, indent=1, default=str))
    fb = [g for g in gates["floor"] if abs(g[2]) > 1.0]
    print(f"FT1_REPORT {a.problem}: {len(rows)} rows -> {d / f'ft1_{a.problem}.csv'}; GATE_FLOOR {'PASS' if not fb else 'FAIL'}; "
          f"GATE_NSYS {sum(1 for g in gates['nsys'] if g[3])}/{len(gates['nsys'])}")
    return 0 if not fb else 1


if __name__ == "__main__":
    raise SystemExit(main())
