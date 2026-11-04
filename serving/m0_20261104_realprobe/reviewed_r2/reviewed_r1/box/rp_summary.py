#!/usr/bin/env python3
"""Summary of one real-weight probe batch (stdlib only, no torch): applies PREREG.md's rules to the stage records.

  python3 -I serving/m0_20261104_realprobe/box/rp_summary.py --results <results dir>

Writes <results>/SUMMARY.json and <results>/REPORT.md. Exit: 0 NO BLOCKER and complete; 3 NO BLOCKER in what ran but
incomplete; 4 the fetch failed closed (pin / content address / mirror): the real-weight questions were not answered,
tell T3; 1 at least one BLOCKER (stop the first check, go to Yannic). Rules (PREREG.md section 3) live in blockers().
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

STAGES = (("01_q5build", "q5build"), ("02_q1", "q1"), ("01b_stockwarm", "stockwarm"), ("03_q3", "q3"), ("04_q2", "q2"), ("05_q4", "q4"))
GPU_STAGES = ("q5build", "q1", "q3", "q4")
TIMEOUT_RC = (124, 137)
ILLEGAL = re.compile(r"illegal memory access|an illegal instruction|unspecified launch failure|misaligned address|"
                     r"CUDA error|cudaErrorLaunchFailure|device-side assert", re.I)
Q1_PLANNED = 24
Q3_PLANNED = 24


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return None


def finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def fmt(v, spec=".3e") -> str:
    return format(v, spec) if finite(v) else str(v)


def stage_state(root: Path, d: str, name: str) -> dict:
    sd = root / d
    st = {"stage": name, "dir": d}
    if (root / f"{d}.skipped").exists():
        st["state"] = "SKIPPED"
        st["why"] = (root / f"{d}.skipped").read_text().strip()
        return st
    if not sd.exists():
        st["state"] = "NOT RUN"
        return st
    rc_txt = (sd / "exitcode").read_text().strip() if (sd / "exitcode").exists() else None
    st["rc"] = int(rc_txt) if rc_txt and rc_txt.lstrip("-").isdigit() else rc_txt
    prog = (sd / "run/progress.txt").read_text().splitlines() if (sd / "run/progress.txt").exists() else []
    st["progress"] = prog[0] if prog else None
    js = load(sd / f"run/stage_{name}.json")
    st["json"] = js is not None
    st["verdict"] = (js or {}).get("verdict")
    logtxt = ""
    for lf in [sd / f"{name}.log"] + sorted((sd / "run").glob("rank_*.log")) if (sd / "run").exists() else [sd / f"{name}.log"]:
        if lf.exists():
            logtxt += lf.read_text(errors="replace")[-400000:]
    m = ILLEGAL.search(logtxt)
    st["illegal"] = m.group(0) if m else None
    if st["rc"] in TIMEOUT_RC:
        st["state"] = "CAPPED-WAITING" if (st["progress"] or "").startswith("wait:") else "HANG"
    elif st["rc"] is None:
        st["state"] = "NO EXIT CODE"
    elif st["rc"] == 0 and js is not None and st["verdict"] not in (None, "CRASH"):
        st["state"] = "OK"
    else:
        st["state"] = "CRASH"
        st["error"] = (js or {}).get("error")
    return st


def blockers(root: Path, states: dict, recs: dict, fetch: dict) -> tuple:
    """(blockers, incomplete, stop_tell_t3, reports). Pre-registered (PREREG.md section 3); never thresholds on Q3's gap."""
    B, I, T3, R = [], [], [], []
    for name in GPU_STAGES + ("q2",):
        st = states.get(name, {})
        s = st.get("state")
        if s == "HANG":
            B.append(f"B1 hang: stage {name} killed by its cap during '{st.get('progress')}' (rc {st.get('rc')})")
        elif s in ("CRASH", "NO EXIT CODE"):
            B.append(f"B1 crash: stage {name} {s} rc {st.get('rc')}: {str(st.get('error'))[:200]}")
        elif s == "CAPPED-WAITING":
            I.append(f"stage {name} capped while waiting for data ({st.get('progress')})")
        elif s in ("NOT RUN", "SKIPPED"):
            I.append(f"stage {name} {s}")
        if st.get("illegal"):
            B.append(f"B1 illegal access / CUDA error text in stage {name}'s log: '{st['illegal']}'")
    # Q5
    q5 = recs.get("q5build")
    if q5:
        for r in q5.get("ranks", []):
            rk = r.get("rank")
            if r.get("rc") not in (0,) or r.get("verdict") in ("CRASH", "NO RECORD"):
                B.append(f"B1/B6 Q5 rank {rk}: rc {r.get('rc')} verdict {r.get('verdict')} {str(r.get('error'))[:160]}")
            for f in r.get("forwards", []):
                if f.get("nonfinite"):
                    B.append(f"B2 nonfinite: Q5 rank {rk} T{f['T']}: {f['nonfinite']} elements")
        for rk in q5.get("build_failure_ranks", []):
            B.append(f"B6 default-environment build failure: Q5 rank {rk}")
        for r in q5.get("ranks", []):
            if r.get("verdict") == "NOT FAST" and r.get("rank") not in q5.get("build_failure_ranks", []):
                R.append(f"Q5 rank {r.get('rank')} not fast on synthetic weights without a build failure: {str(r.get('reason'))[:200]}")
        if q5.get("ranks") is not None and len(q5["ranks"]) != 8:
            B.append(f"B6 Q5: {len(q5['ranks'])} rank records, 8 expected")
    # Q1
    q1 = recs.get("q1")
    if q1:
        nd = 0
        for it in q1.get("items", []):
            tag = f"L{it.get('layer')} r{it.get('rank')}"
            p = it.get("path")
            if p == "ERROR":
                B.append(f"B1 crash: Q1 {tag} raised {str(it.get('error'))[:220]}")
                continue
            if p == "FALLBACK":
                B.append(f"B3 fallback: Q1 {tag}: {str(it.get('reason'))[:220]}")
            elif p == "FAST":
                if it.get("build") != "SC6" and str(it.get("build", "")).startswith(("LUT", "MIXED")):
                    B.append(f"B4 LUT: Q1 {tag} selected build {it.get('build')}")
                elif it.get("build") == "PRMT":
                    R.append(f"Q1 {tag}: plain PRMT build (not SC6): an extra cold build at startup")
                for f in it.get("forwards", []):
                    if f.get("nonfinite"):
                        B.append(f"B2 nonfinite: Q1 {tag} forward T{f['T']}: {f['nonfinite']}")
                for g in (it.get("replay") or {}).get("gates", []):
                    if g.get("nonfinite"):
                        B.append(f"B2 nonfinite: Q1 {tag} self-test replay {g['label']}: {g['nonfinite']}")
                if it.get("replay_matches_module_log") is False:
                    R.append(f"Q1 {tag}: the full-precision replay's summary differs from the module's logged self-test")
            else:
                nd += 1
        if nd or len(q1.get("items", [])) < Q1_PLANNED:
            I.append(f"Q1: {Q1_PLANNED - sum(1 for i in q1.get('items', []) if i.get('path') in ('FAST', 'FALLBACK'))} of {Q1_PLANNED} "
                     f"(layer, rank) items not measured (no data / no time)")
    elif states.get("q1", {}).get("state") == "OK":
        I.append("Q1: no record")
    # Q3
    q3 = recs.get("q3")
    if q3:
        meas = 0
        for it in q3.get("items", []):
            tag = f"L{it.get('layer')} r{it.get('rank')}"
            if it.get("status") == "ERROR":
                B.append(f"B1 crash: Q3 {tag} raised {str(it.get('error'))[:220]}")
            if it.get("status") == "FALLBACK":
                B.append(f"B3 fallback: Q3 {tag}: {it.get('prepare_log')}")
            if it.get("status") == "FAST":
                meas += 1
                if str(it.get("build")) == "LUT":
                    B.append(f"B4 LUT: Q3 {tag}")
                for c in it.get("cases", []):
                    if c["nonfinite"]["m0d"]:
                        B.append(f"B2 nonfinite: Q3 {tag} {c['case']}: {c['nonfinite']['m0d']} M0d elements")
                    st = {k: v for k, v in c["nonfinite"].items() if k != "m0d" and v}
                    if st:
                        R.append(f"Q3 {tag} {c['case']}: stock nonfinite {st}")
        for c in q3.get("layer_sums", []):
            if c["nonfinite"]["m0d"]:
                B.append(f"B2 nonfinite: Q3 layer sum L{c['layer']} {c['case']}")
        if meas < Q3_PLANNED:
            I.append(f"Q3: {Q3_PLANNED - meas} of {Q3_PLANNED} (layer, rank) items not measured")
    # Q2
    q2 = recs.get("q2")
    if q2:
        for g in q2.get("guard_failures", []):
            B.append(f"B3 certain fallback: Q2 layer {g['layer']} guard refusal {[(x['rank'], x['refusal']) for x in g['ranks']][:3]}")
        for L in q2.get("header_failures", []):
            B.append(f"B3 certain fallback: Q2 layer {L} header / exclusion does not match the fast path's contract")
        for L in q2.get("lut_layers", []):
            B.append(f"B4 LUT: Q2 layer {L}: a sampled scale byte outside 0x08..0x7E (that rank-layer selects the LUT build)")
        for L in q2.get("prmt_not_sc6_layers", []):
            R.append(f"Q2 layer {L}: a sampled scale byte below 0x40: plain PRMT build there (extra cold build)")
        if q2.get("measured_layers", 0) < 60:
            I.append(f"Q2: {60 - q2.get('measured_layers', 0)} of 60 layers without their small tensors")
        if not q2.get("config", {}).get("post_norm_eps_equals_kernel", False):
            B.append("B3 certain fallback: Q2 config post_norm_eps != the kernel's 1e-8")
    # Q4
    q4 = recs.get("q4")
    if q4:
        why = q4.get("numerics_why") or []
        inv_only = [w for w in why if "expected" in w and "missing" in w]
        real = [w for w in why if w not in inv_only]
        for w in real[:20]:
            B.append(f"B5 Q4 numerics: {w}")
        if inv_only:
            I.append(f"Q4 numerics incomplete: {inv_only[0]}")
        for r in q4.get("soak", []):
            if not r.get("pass"):
                B.append(f"B5 Q4 soak {r.get('config')} T{r.get('T')}: fail {r.get('fail')} synced fail {len(r.get('synced_fail', []))} "
                         f"bits differ synced {r.get('synced_bits_differ')} queued {r.get('queued_bits_differ')} {r.get('error', '')}")
            if r.get("nonfinite"):
                B.append(f"B2 nonfinite: Q4 soak {r.get('config')} T{r.get('T')}: {r['nonfinite']}")
        for c in q4.get("cases", []):
            if c.get("nonfinite"):
                B.append(f"B2 nonfinite: Q4 {c['kind']}@{c['lo']} {c['config']} {c['case']}: {c['nonfinite']}")
        if not q4.get("soak_complete"):
            I.append("Q4 soak incomplete")
    # fetch
    ab = (fetch or {}).get("abort")
    if ab:
        if ab.get("kind") in ("pin_mismatch", "missing_content_address", "fatal_http", "budget"):
            T3.append(f"fetch aborted ({ab['kind']}): {ab.get('error')}")
        else:
            I.append(f"fetch aborted ({ab.get('kind')}): {ab.get('error')}")
    elif fetch and fetch.get("status") != "complete":
        I.append(f"fetch {fetch.get('status')}: {fetch.get('items_done')}/{fetch.get('items_total')} items")
    return B, I, T3, R


# ---------------------------------------------------------------------------------------------- report tables
def q1_rows(q1: dict) -> list:
    out = []
    for it in q1.get("items", []):
        row = {"layer": it.get("layer"), "rank": it.get("rank"), "path": it.get("path"), "build": it.get("build"),
               "reason": it.get("reason") or it.get("why")}
        gates = (it.get("replay") or {}).get("gates", [])
        small = [g for g in gates if isinstance(g.get("T"), int) and g["T"] < 8 and "row" in g]
        big = [g for g in gates if isinstance(g.get("T"), int) and g["T"] >= 8 and not g["label"].startswith("iso")]
        iso = [g for g in gates if g["label"].startswith("iso")]
        pooled = next((g for g in gates if "pooled" in g["label"]), None)
        if small:
            w = max(small, key=lambda g: g["row"])
            row["t8_row_worst"] = (w["row"], w["bounds"]["row"], w["label"])
        if pooled:
            row["pooled"] = (pooled["batch"], pooled["bounds"]["batch"])
        if big:
            wb = max(big, key=lambda g: g["batch"])
            wr = max(big, key=lambda g: g["row"])
            row["batch_worst"] = (wb["batch"], wb["bounds"]["batch"], wb["label"])
            row["row_worst"] = (wr["row"], wr["bounds"]["row"], wr["label"])
        if iso:
            we = max(iso, key=lambda g: g["expert"])
            row["expert_worst"] = (we["expert"], we["bounds"]["expert"], we["label"])
        row["replay_matches"] = it.get("replay_matches_module_log")
        row["hook_s"] = it.get("hook_s")
        out.append(row)
    return out


def q3_tables(q3: dict) -> dict:
    per = {}
    for it in q3.get("items", []):
        if it.get("status") != "FAST":
            continue
        for c in it["cases"]:
            per.setdefault(c["case"], []).append(c)
    rows = []
    for name, cs in per.items():
        vm = [c["vs_marlin"] for c in cs]
        aa = [c["stock_aa"]["batch"] for c in cs]
        ratio = [c["gap_over_aa"].get("batch") for c in cs if finite(c["gap_over_aa"].get("batch"))]
        rows.append({"case": name, "n": len(cs), "vs_stock_max": max(vm), "vs_stock_median": statistics.median(vm),
                     "aa_max": max(aa), "aa_median": statistics.median(aa),
                     "aa_zero_items": sum(1 for x in aa if x == 0),
                     "gap_over_aa_median": statistics.median(ratio) if ratio else None,
                     "row_vs_stock_max": max(c["row_vs_marlin"] for c in cs), "aa_row_max": max(c["stock_aa"]["row"] for c in cs),
                     "bit_min": min(c["marlin_bit_equal"] for c in cs), "aa_bit_min": min(c["stock_aa"]["bit"] for c in cs),
                     "bit_routed_min": min((c.get("marlin_bit_equal_routed_rows") for c in cs if c.get("marlin_bit_equal_routed_rows") is not None), default=None),
                     "expert_max": max((c.get("expert_vs_marlin") for c in cs if c.get("expert_vs_marlin") is not None), default=None),
                     "vs_oracle_max": max((c.get("vs_oracle") for c in cs if c.get("vs_oracle") is not None), default=None),
                     "oracle_vs_stock_max": max((c.get("oracle_vs_marlin") for c in cs if c.get("oracle_vs_marlin") is not None), default=None),
                     "local_routes_per_token": statistics.mean(c["local_routes"] / c["T"] for c in cs) if "local_routes" in cs[0] else None,
                     "m0d_nonfinite": sum(c["nonfinite"]["m0d"] for c in cs)})
    order = {f"{f}{t}": (i, j) for i, f in enumerate(("R", "E")) for j, t in enumerate((1, 4, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144,
                                                                                         160, 176, 192, 208, 224, 240, 256))}
    rows.sort(key=lambda r: order.get(r["case"], (9, r["case"])))
    sums = [{"layer": c["layer"], "case": c["case"], "vs_stock": c["vs_marlin"], "aa": c["stock_aa"]["batch"], "row": c["row_vs_marlin"],
             "aa_row": c["stock_aa"]["row"], "bit": c["marlin_bit_equal"], "aa_bit": c["stock_aa"]["bit"], "gap_over_aa": c["gap_over_aa"].get("batch"),
             "vs_oracle": c.get("vs_oracle"), "oracle_vs_stock": c.get("oracle_vs_marlin")} for c in q3.get("layer_sums", [])]
    return {"per_case": rows, "layer_sums": sums}


def report(d: dict) -> list:
    L = [f"# M0d real-weight probe: summary ({d['generated_utc']})", "",
         f"**{d['verdict']}**", "",
         "Rules: PREREG.md (sealed md5 in PINS / MD5SUMS). MEASURED values below are copied by script from the stage JSON.", ""]
    L += ["## Blockers (each stops the first check and goes to Yannic)", ""] + ([f"- {b}" for b in d["blockers"]] or ["- none"]) + [""]
    L += ["## Stop and tell T3 (fetch failed closed)", ""] + ([f"- {b}" for b in d["stop_tell_t3"]] or ["- none"]) + [""]
    L += ["## Incomplete (not measured, not a pass)", ""] + ([f"- {b}" for b in d["incomplete"]] or ["- none"]) + [""]
    L += ["## Report-only flags", ""] + ([f"- {b}" for b in d["reports"]] or ["- none"]) + [""]
    L += ["## Stages", "", "| stage | state | rc | verdict | last progress | P4 clocks (report) |", "|---|---|---|---|---|---|"]
    for name, st in d["stages"].items():
        L.append(f"| {name} | {st.get('state')} | {st.get('rc')} | {st.get('verdict')} | {st.get('progress')} | {d['p4'].get(name)} |")
    L.append("")
    f = d.get("fetch") or {}
    if f:
        L += ["## Fetch (Q-all)", "", f"- status {f.get('status')}, {f.get('items_done')}/{f.get('items_total')} items, "
              f"{(f.get('bytes_used') or 0) / 1e9:.3f} GB of the {(f.get('cap_bytes') or 0) / 1e9:.1f} GB cap, {f.get('mb_per_s')} MB/s, "
              f"elapsed {f.get('elapsed_s')} s; client {f.get('client')}; abort {f.get('abort')}"]
        for g, v in (f.get("groups") or {}).items():
            L.append(f"  - {g}: {v.get('done')}/{v.get('items')} items, {v.get('bytes_done', 0) / 1e9:.3f} of {v.get('bytes_planned', 0) / 1e9:.3f} GB")
        L.append("")
    q5 = d["recs"].get("q5build")
    if q5:
        ms = [r.get("module_seconds") or {} for r in q5.get("ranks", [])]
        L += ["## Q5 judge-default build (8 racing ranks)", "",
              f"- module-logged seconds per rank (build / repack / test): {[(m.get('build'), m.get('repack'), m.get('test')) for m in ms]}",
              f"- process uid {q5.get('process', {}).get('uid')} user {q5.get('process', {}).get('user')}, nproc {q5.get('process', {}).get('nproc')}; "
              f"env overrides absent: {q5.get('judge_default_env')}; env {q5.get('env_vars')}",
              f"- default build root {q5.get('build_root')}; libraries {q5.get('libraries')}; all under the root: {q5.get('libraries_under_build_root')}",
              f"- ranks wall {q5.get('ranks_wall_s')} s; builds selected {q5.get('builds_selected')}; files written outside mounts: "
              f"{(q5.get('written_since_marker') or {}).get('n')} ({(q5.get('written_since_marker') or {}).get('by_prefix')})", "",
              "| rank | rc | verdict | build | hook wall s | rank wall s | module log (last) |", "|---|---|---|---|---|---|---|"]
        for r in q5.get("ranks", []):
            L.append(f"| {r.get('rank')} | {r.get('rc')} | {r.get('verdict')} | {r.get('build')} | {r.get('hook_wall_s')} | {r.get('wall_s')} | "
                     f"{str((r.get('log') or [''])[-1])[:160]} |")
        L.append("")
    sw = d["recs"].get("stockwarm")
    if sw:
        L += ["## Stock warm-up (report only)", "", f"- prepare {sw.get('prepare_s')} s, first / second call per T: "
              f"{[(c['T'], c['first_s'], c['second_s']) for c in sw.get('calls', [])]}", ""]
    q1 = d["recs"].get("q1")
    if q1:
        L += ["## Q1 real prepare_layer (full first-layer sweep forced; value / bound; gates are strict <)", "",
              "| layer | rank | path | build | T<8 worst row | pooled 28 rows | T>=8 worst batch | worst row | iso worst expert | replay = log | hook s |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in q1_rows(q1):
            def vb(k):
                v = r.get(k)
                return f"{fmt(v[0])} / {v[1]}" + (f" ({v[2]})" if len(v) > 2 else "") if v else "-"
            L.append(f"| {r['layer']} | {r['rank']} | {r['path']} | {r['build'] or str(r['reason'])[:80]} | {vb('t8_row_worst')} | {vb('pooled')} | "
                     f"{vb('batch_worst')} | {vb('row_worst')} | {vb('expert_worst')} | {r['replay_matches']} | {r['hook_s']} |")
        L.append("")
    q3 = d["recs"].get("q3")
    if q3:
        t = q3_tables(q3)
        L += ["## Q3 M0d vs stock Marlin vs stock A/A on real weights (REPORT ONLY; no threshold)", "",
              "Per case over the measured (layer, rank) items. R = Gaussian stream, E = embedding-row stream, both through the layer's "
              "real pre-FFN norm, router + bias + routing, pre-expert projection and pre-expert norm (limits: PREREG.md Q3).", "",
              "| case | n | vs stock max | median | stock A/A max | median | A/A = 0 items | gap/AA median | row max | A/A row max | bit min | A/A bit min | bit (routed rows) min | expert max | vs oracle max | oracle vs stock max | local routes / token |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in t["per_case"]:
            L.append(f"| {r['case']} | {r['n']} | {fmt(r['vs_stock_max'])} | {fmt(r['vs_stock_median'])} | {fmt(r['aa_max'])} | {fmt(r['aa_median'])} | "
                     f"{r['aa_zero_items']} | {fmt(r['gap_over_aa_median'], '.2f')} | {fmt(r['row_vs_stock_max'])} | {fmt(r['aa_row_max'])} | "
                     f"{fmt(r['bit_min'], '.4f')} | {fmt(r['aa_bit_min'], '.4f')} | {fmt(r['bit_routed_min'], '.4f')} | {fmt(r['expert_max'])} | "
                     f"{fmt(r['vs_oracle_max'])} | {fmt(r['oracle_vs_stock_max'])} | {fmt(r['local_routes_per_token'], '.3f')} |")
        if t["layer_sums"]:
            L += ["", "Full layer (all 8 EP ranks' partials summed in FP32, one BF16 rounding; the all-reduce's input):", "",
                  "| layer | case | vs stock | stock A/A | gap/AA | row | A/A row | bit | A/A bit | vs oracle | oracle vs stock |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in t["layer_sums"]:
                L.append(f"| {r['layer']} | {r['case']} | {fmt(r['vs_stock'])} | {fmt(r['aa'])} | {fmt(r['gap_over_aa'], '.2f')} | {fmt(r['row'])} | "
                         f"{fmt(r['aa_row'])} | {fmt(r['bit'], '.4f')} | {fmt(r['aa_bit'], '.4f')} | {fmt(r['vs_oracle'])} | {fmt(r['oracle_vs_stock'])} |")
        L += ["", "Token-flip bound: NOT ESTIMATED by rule (PREREG.md Q3): this batch has no attention, residual stream, later layers or LM "
              "head, so a layer-level gap cannot be turned into a flip probability. See the stock A/A column for stock's own spread.", ""]
    q2 = d["recs"].get("q2")
    if q2:
        meas = [x for x in q2.get("layers", []) if x.get("status") == "MEASURED"]
        se = [x.get("sampled_experts", 0) for x in meas]
        L += ["## Q2 all 60 NVFP4 layers (guards without expert bytes; sampled scale bytes)", "",
              f"- measured layers {q2.get('measured_layers')}/60; config post_norm_eps {q2.get('config', {}).get('post_norm_eps')} "
              f"(== kernel 1e-8: {q2.get('config', {}).get('post_norm_eps_equals_kernel')}); header failures {q2.get('header_failures')}",
              f"- guard refusals {q2.get('guard_failures')}; LUT layers {q2.get('lut_layers')}; plain-PRMT layers {q2.get('prmt_not_sc6_layers')}",
              f"- sampled experts per layer: min {min(se) if se else None}, median {statistics.median(se) if se else None}, max {max(se) if se else None} (of 256)",
              f"- norm: worst |eff| min {min((x['norm']['eff_abs_min'] for x in meas), default=None)}, inexact elements total "
              f"{sum(x['norm']['inexact_elements'] for x in meas)}; scale byte range over all samples: "
              f"{min((s['min'] for x in meas for s in x['scale_bytes'] if s.get('min') is not None), default=None)}.."
              f"{max((s['max'] for x in meas for s in x['scale_bytes'] if s.get('max') is not None), default=None)}",
              f"- layers 0 / 61: {q2.get('bf16_layers')}", ""]
    q4 = d["recs"].get("q4")
    if q4:
        cs = q4.get("cases", [])
        L += ["## Q4 the 14 unqualified widths, synthetic weights (qualification rules)", "",
              f"- numerics: {q4.get('numerics_verdict')} on {len(cs)}/{len(q4.get('expected_inventory', []))} cases; worst vs oracle "
              f"{fmt(max((c['vs_oracle'] for c in cs), default=None))}, worst row vs oracle {fmt(max((c['row_vs_oracle'] for c in cs), default=None))}, "
              f"worst vs stock {fmt(max((c.get('vs_marlin', 0) for c in cs), default=None))}, min bit share {fmt(min((c.get('marlin_bit_equal', 1) for c in cs), default=None), '.4f')}",
              f"- why: {q4.get('numerics_why')}",
              f"- soak (bit-exact queued vs synced): {q4.get('soak_verdict')}, complete {q4.get('soak_complete')}; "
              f"{sum(r.get('N', 0) for r in q4.get('soak', []))} queued replays, queued mismatches {sum(r.get('queued_bits_differ', 0) for r in q4.get('soak', []))}, "
              f"synced mismatches {sum(r.get('synced_bits_differ', 0) for r in q4.get('soak', []))}", ""]
    L += ["## Not established by this batch", "",
          "- real activations; TP8 / EP8 collectives; the full model; DFlash acceptance; exact-token agreement with stock; TTFT; throughput.",
          "- No timing result is claimed from this batch (clock dips are recorded, not gated).", ""]
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    a = ap.parse_args(argv)
    root = Path(a.results)
    import time
    states = {name: stage_state(root, d, name) for d, name in STAGES}
    recs = {name: load(root / d / f"run/stage_{name}.json") for d, name in STAGES}
    fetch = load(root / "fetch/fetch_state.json")
    abort = load(root / "fetch/FETCH_ABORT.json")
    if fetch is not None and abort and not fetch.get("abort"):
        fetch["abort"] = abort
    if fetch is None and abort:
        fetch = {"status": "aborted", "abort": abort}
    p4 = {}
    for d, name in STAGES:
        f = root / d / "p4.txt"
        p4[name] = (f.read_text().strip().splitlines() or ["?"])[-1][:80] if f.exists() else None
    B, I, T3, R = blockers(root, states, recs, fetch)
    if B:
        verdict, rc = f"REALPROBE BLOCKER ({len(B)}): stop the first check and go to Yannic", 1
    elif T3:
        verdict, rc = "REALPROBE FETCH FAILED CLOSED: real-weight questions not answered; stop and tell T3", 4
    elif I:
        verdict, rc = f"REALPROBE NO BLOCKER IN WHAT RAN; INCOMPLETE ({len(I)} items)", 3
    else:
        verdict, rc = "REALPROBE NO BLOCKER; COMPLETE", 0
    d = {"verdict": verdict, "exit": rc, "blockers": B, "incomplete": I, "stop_tell_t3": T3, "reports": R, "stages": states, "fetch": fetch,
         "p4": p4, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "recs": {k: v for k, v in recs.items() if v}}
    out = {k: v for k, v in d.items() if k != "recs"}
    if recs.get("q3"):
        out["q3_tables"] = q3_tables(recs["q3"])
    if recs.get("q1"):
        out["q1_rows"] = q1_rows(recs["q1"])
    (root / "SUMMARY.json").write_text(json.dumps(out, indent=1, default=str))
    (root / "REPORT.md").write_text("\n".join(report(d)) + "\n")
    print(verdict)
    for b in B[:30]:
        print("  BLOCKER", b)
    for b in T3:
        print("  TELL T3", b)
    for b in I[:20]:
        print("  INCOMPLETE", b)
    return rc


if __name__ == "__main__":
    sys.exit(main())
