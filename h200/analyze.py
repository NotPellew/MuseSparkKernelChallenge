#!/usr/bin/env python3
"""After the rental, locally: merge a run's results into one markdown report.

usage: python3 h200/analyze.py <okc_h200_<stamp>.tar.gz | h200/results/<stamp> | rental_mirror/<stamp>> [--out R.md]
Sections: environment vs judge, P0 microbenchmarks, time accounting (actual vs estimate), P1 calibration
(replica vs judge per track and worst shapes), P2 tournaments (ranking, duels, what beat the submitted file),
nearby robustness, P3 profiles (ncu summaries, nsys spans), P4 wildcards, failures.
Stdlib only.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import tarfile
from pathlib import Path

H200 = Path(__file__).resolve().parent
REPO = H200.parent


def open_run(arg: str) -> Path:
    p = Path(arg).resolve()
    if p.is_file() and p.name.endswith(".tar.gz"):
        dest = H200 / "results" / "rental"
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(p) as tf:
            tf.extractall(dest, filter="data")
            stamps = sorted({m.name.split("/")[0] for m in tf.getmembers() if m.name.endswith("/results.jsonl")})
        return dest / stamps[-1]
    if (p / "results.jsonl").exists():
        return p
    raise SystemExit(f"{arg}: neither a tarball nor a results dir with results.jsonl")


def remap(path: str | None, resdir: Path) -> Path | None:
    """Paths recorded on the rental -> local copies (results under resdir, repo files under REPO)."""
    if not path:
        return None
    p = Path(path)
    if p.exists():
        return p
    s = str(p)
    stamp = resdir.name
    if f"/results/{stamp}/" in s:
        q = resdir / s.split(f"/results/{stamp}/", 1)[1]
        if q.exists():
            return q
    if f"/{REPO.name}/" in s:
        q = REPO / s.split(f"/{REPO.name}/", 1)[1]
        if q.exists():
            return q
    return None


def load_rows(resdir: Path) -> dict:
    latest = {}
    for line in (resdir / "results.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        latest[r["name"]] = r
    return latest


def jload(p: Path | None):
    try:
        return json.loads(p.read_text()) if p and p.exists() else None
    except Exception:  # noqa: BLE001
        return None


def fmt(v, nd=3):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def section_env(resdir: Path, out: list):
    env = jload(resdir / "env.json") or {}
    c = env.get("container") or env.get("host") or {}
    h = env.get("host") or {}
    smi = c.get("nvidia_smi") or {}
    caps = env.get("caps") or {}
    out += ["## Environment", ""]
    if smi.get("name") and "H200" not in smi.get("name", ""):
        out += [f"**WARNING: this run was on {smi.get('name')}, not an H200: timings are not judge-comparable.**", ""]
    out.append(f"- GPU **{smi.get('name')}**, driver {smi.get('driver_version')}, SM clock {smi.get('clocks.sm')} "
               f"(max {smi.get('clocks.max.sm')}), mem {smi.get('clocks.mem')}, ECC {smi.get('ecc.mode.current')}, "
               f"MIG {smi.get('mig.mode.current')}, power limit {smi.get('power.limit')}")
    cl = h.get("clock_lock") or {}
    out.append(f"- clock lock to 1980 MHz: {'yes' if cl.get('sm_locked') else 'no'} "
               f"({(cl.get('lgc') or {}).get('out', 'not tried')[:100]})")
    ncu = env.get("ncu_status") or {}
    out.append(f"- ncu: {ncu.get('status', 'unknown')} {ncu.get('version') or ''}; RmProfilingAdminOnly="
               f"{h.get('rm_profiling_admin_only')}; caps: " + ", ".join(k for k, v in caps.items() if v))
    mm = c.get("judge_mismatch") or []
    out.append("- versions vs judge: " + ("; ".join(mm) if mm else "all match"))
    pg = jload(resdir / "probe_gpu.json")
    if pg:
        out += ["", "### P0 microbenchmarks vs judge", "", "| metric | rental | judge |", "|---|---|---|"]
        for k, j in (("one_us_gate", 5.18), ("two_us_gate", 6.30), ("overhead_us_gate", 4.06),
                     ("flush_512mb_us", 126), ("copy_1gb_tbps", 4.33), ("sm_mhz_spin", 1980), ("sm_mhz_copy", 1980),
                     ("read32mb_cold_us", None), ("read32mb_warm_us", None), ("overhead_us_nogate", None)):
            if k in pg:
                out.append(f"| {k} | {fmt(pg[k], 2)} | {j if j is not None else ''} |")
    out.append("")


def section_time(rows: dict, out: list):
    out += ["## Time accounting", "", "| phase | experiments | ok | failed/timeout | skipped | actual min | est min |",
            "|---|---|---|---|---|---|---|"]
    by = {}
    for r in rows.values():
        if "/" in r["name"]:
            continue
        b = by.setdefault(r.get("phase"), [0, 0, 0, 0, 0.0, 0.0])
        b[0] += 1
        b[1] += r["status"] == "ok"
        b[2] += r["status"] in ("failed", "timeout")
        b[3] += r["status"] in ("skipped", "partial")
        b[4] += r.get("wall_s") or 0
        b[5] += (r.get("est_s") or 0) if r["status"] not in ("skipped",) else 0
    for ph in sorted(by):
        b = by[ph]
        out.append(f"| {ph} | {b[0]} | {b[1]} | {b[2]} | {b[3]} | {b[4] / 60:.1f} | {b[5] / 60:.1f} |")
    out += ["", "Per experiment (actual vs estimate, for the next plan):", "", "| name | status | wall s | est s |",
            "|---|---|---|---|"]
    for r in rows.values():
        if r["status"] != "skipped":
            out.append(f"| {r['name']} | {r['status']} | {r.get('wall_s')} | {r.get('est_s')} |")
    bad = [r for r in rows.values() if r["status"] in ("failed", "timeout", "interrupted", "partial")]
    if bad:
        out += ["", "### Failures", ""]
        for r in bad:
            tail = "\n".join((r.get("tail") or "").splitlines()[-8:])
            m = r.get("metrics") or {}
            keep = f" (kept {m.get('n_shapes')} measured shapes: {m.get('json')})" if m.get("partial") else ""
            crash = " [shape crashed]" if r.get("rc") == 4 else ""
            out += [f"- **{r['name']}** {r['status']} rc={r.get('rc')}{crash} {r.get('note', '')}{keep}", "", "```",
                    tail, "```"]
    sk = [r for r in rows.values() if r["status"] == "skipped"]
    if sk:
        out += ["", "Skipped: " + "; ".join(f"{r['name']} ({r.get('note')})" for r in sk)]
    out.append("")


def replica_json(r: dict, resdir: Path):
    m = r.get("metrics") or {}
    return jload(remap(m.get("json"), resdir))


def section_calib(rows: dict, resdir: Path, out: list):
    cal = [r for r in rows.values() if ".calib." in r["name"] or (r.get("phase") == "P1" and "/" not in r["name"]
                                                                    and (r.get("metrics") or {}).get("judge_speedup"))]
    if not cal:
        return
    out += ["## P1 calibration: replica on the rental vs the judge", "",
            "Positive d% = the rental measures slower than the judge. Use the median d% per track as the bias when "
            "reading that track's tournament numbers. bf16.flushgate (flush-then-gate order, 5 shapes) vs "
            "bf16.calib.submission (gate-then-flush): whichever sits closer to the judge is its order.", "",
            "| experiment | baseline | judge x | replica x | ours d% median | ours mean abs d% | SGLang d% median | status |",
            "|---|---|---|---|---|---|---|---|"]
    for r in cal:
        m = r.get("metrics") or {}
        out.append(f"| {r['name']} | {m.get('baseline_mode', '')} | {fmt(m.get('judge_speedup'))} | {fmt(m.get('speedup'))} | "
                   f"{fmt(m.get('ours_time_median_dpct'), 1)} | {fmt(m.get('ours_time_mean_abs_dpct'), 1)} | "
                   f"{fmt(m.get('sglang_time_median_dpct'), 1)} | {r['status']} |")
    for r in cal:
        js = replica_json(r, resdir)
        if not js:
            continue
        prof = remap(js.get("compare_profile"), resdir)
        judge = {}
        if prof:
            sys.path.insert(0, str(H200))
            import replica_core as rc  # noqa: E402  (stdlib-only parts)
            judge = rc.load_okc_profile(prof)["shapes"]
        dev = []
        for s in js.get("shapes_detail", []):
            j = judge.get(s.get("label"))
            jy = (j or {}).get("yours_net_ns") or (j or {}).get("yours_ns")
            if j and jy and s.get("ours_net_ns"):
                dev.append((s["ours_net_ns"] / jy - 1, s["label"], s["ours_net_ns"] / 1e3, jy / 1e3,
                            (s.get("baseline_ns") or 0) / 1e3, (j.get("sglang_ns") or 0) / 1e3))
        if dev:
            dev.sort(key=lambda x: -abs(x[0]))
            out += ["", f"{r['name']}: largest per-shape deviations (ours rental / judge, SGLang rental / judge, us)", "",
                    "| shape | ours rental | ours judge | d% | SGLang rental | SGLang judge |", "|---|---|---|---|---|---|"]
            for d, lab, a, b, c, e in dev[:8]:
                out.append(f"| {lab} | {a:.2f} | {b:.2f} | {100 * d:+.1f} | {c:.2f} | {e:.2f} |")
    out.append("")


def duel_verdict(rk: dict) -> tuple[str, float | None, list | None]:
    """confirmed: paired duel CI entirely above 1; promising: duel > 1 but CI touches 1; loser: duel <= 1; unpaired:
    no duel ran (only the unpaired vs-incumbent number). The CI is the UNFLOORED bootstrap CI (duel_ci_raw) when the
    run recorded it: the judge-style CI has a +-1.5% floor, so it could only ever confirm gains >= ~1.5%."""
    d, ci = rk.get("duel_paired_vs_incumbent"), rk.get("duel_ci_raw") or rk.get("duel_ci")
    if d is None:
        return "unpaired", None, None
    if ci and ci[0] and ci[0] > 1.0:
        return "confirmed", d, ci
    return ("promising" if d > 1.0 else "loser"), d, ci


def section_tournaments(rows: dict, resdir: Path, out: list):
    ts = [r for r in rows.values() if "/" not in r["name"] and (".tournament" in r["name"]
                                                                or "incumbent" in (r.get("metrics") or {}))]
    if not ts:
        return
    out += ["## P2 tournaments", "",
            "speedup vs SGLang: the baseline column says where the SGLang time came from (paired, cached = this "
            "session's P1 run, standin = the judge's okc profile numbers mixed with rental times: indicative only). "
            "vs incumbent = load-weighted incumbent time / candidate time from separate processes (unpaired). Only a "
            "paired duel (same process, swapped order, judge statistics) decides.", ""]
    verdicts = []
    for r in ts:
        rk = jload(remap(r.get("out"), resdir) / "ranking.json") if r.get("out") and remap(r.get("out"), resdir) else None
        rk = rk or jload(resdir / "exp" / r["name"].replace("/", "_") / "ranking.json")
        m = r.get("metrics") or {}
        out += [f"### {r['name']} ({r['status']}, {r.get('note', '')})", ""]
        if rk:
            out += ["| rank | candidate | status | speedup vs SGLang | baseline | vs incumbent | tests | note |",
                    "|---|---|---|---|---|---|---|---|"]
            for i, p in enumerate(rk.get("table", [])):
                out.append(f"| {i + 1} | {p['candidate']} | {p['status']} | {fmt(p.get('speedup'), 4)} | "
                           f"{p.get('baseline_mode') or ''} | {fmt(p.get('vs_incumbent'), 4)} | {p.get('tests') or ''} | "
                           f"{p.get('note') or ''} |")
            v, d, ci = duel_verdict(rk)
            if d is not None:
                out.append(f"\nPaired duel {rk.get('duel_candidate') or m.get('best')} vs incumbent: x{d:.4f}"
                           + (f" CI [{ci[0]:.4f}, {ci[1]:.4f}]" if ci and ci[0] else "") + f" -> **{v}**")
            if m.get("best"):
                verdicts.append((r.get("track"), m.get("best"), m.get("best_vs_incumbent"), v, d, ci))
        out.append("")
    out += ["### What beat the submitted file", ""]
    conf = [x for x in verdicts if x[3] == "confirmed"]
    prom = [x for x in verdicts if x[3] == "promising" or (x[3] == "unpaired" and (x[2] or 0) > 1.015)]
    noref = [x for x in verdicts if x[3] == "unpaired" and x[2] is None]
    lose = [x for x in verdicts if x not in conf and x not in prom and x not in noref]
    if noref:
        out += ["No comparison (the incumbent run failed or had no usable shapes): "
                + "; ".join(f"{t} best `{b}`" for t, b, *_ in noref), ""]
    if conf:
        for t, b, v, _, d, ci in conf:
            out.append(f"- **{t}**: `{b}` paired duel x{d:.4f} CI [{ci[0]:.4f}, {ci[1]:.4f}] (unpaired x{fmt(v, 4)}) "
                       "-> candidate for the next okc check")
    else:
        out.append("- nothing beat an incumbent in a paired duel (or no candidates were provided)")
    if prom:
        out += ["", "Promising, NOT confirmed (re-run a paired `--vs` duel before spending an okc check):"]
        for t, b, v, verdict, d, ci in prom:
            out.append(f"- {t}: `{b}` unpaired x{fmt(v, 4)}" + (f", duel x{d:.4f} CI [{ci[0]:.4f}, {ci[1]:.4f}]"
                                                                 if d is not None and ci else " (no duel ran)"))
    if lose:
        out += ["", "Did not beat the incumbent: " + "; ".join(
            f"{t} `{b}` (unpaired x{fmt(v, 4)}" + (f", duel x{d:.4f})" if d is not None else ")") for t, b, v, _, d, _ in lose)]
    out.append("")


def section_nearby(rows: dict, resdir: Path, out: list):
    nb = [r for r in rows.values() if ".nearby." in r["name"]]
    if not nb:
        return
    out += ["## Nearby-shape robustness (final review reruns nearby shapes)", "",
            "geomean / min = the replica's nearby shapes only; worst shapes include the ad-hoc edge shapes and "
            "anchors; failed = shapes with a failed reference check (any > 0 is a correctness bug off the scored "
            "shapes); anchor d% = our time on the scored anchor shapes vs the judge's profile (calibration).", "",
            "| experiment | status | geomean x | min x | failed | anchor d% | worst shapes |",
            "|---|---|---|---|---|---|---|"]
    for r in nb:
        m = r.get("metrics") or {}
        js = replica_json(r, resdir) or {}
        worst = sorted((s for s in js.get("shapes_detail", []) if s.get("speedup")), key=lambda s: s["speedup"])[:3]
        failed = m.get("failed_shapes") or js.get("failed_shapes") or []
        out.append(f"| {r['name']} | {r['status']} | {fmt(m.get('nearby_geomean'))} | {fmt(m.get('nearby_min'))} | "
                   f"{len(failed) if isinstance(failed, list) else failed} | {fmt(m.get('ours_time_median_dpct'), 1)} | "
                   + "; ".join(f"{s['label']} x{s['speedup']:.3f}" for s in worst) + " |")
        if isinstance(failed, list) and failed:
            out.append(f"|  | FAILED CHECKS: {'; '.join(str(x) for x in failed[:6])} | | | | | |")
    out.append("")


def section_profiles(rows: dict, resdir: Path, out: list):
    pr = [r for r in rows.values() if is_profile(r["name"])]
    if not pr:
        return
    out += ["## P3 profiles", ""]
    for r in pr:
        d = remap(r.get("out"), resdir) or resdir / "exp" / r["name"].replace("/", "_")
        out.append(f"### {r['name']} ({r['status']}{', ' + r.get('note', '') if r.get('note') else ''})")
        if r.get("decides"):
            out.append(f"_decides: {r['decides']}_")
        out.append("")
        for f in sorted(d.glob("*.summary.csv")):
            with open(f) as fh:
                rr = list(csv.DictReader(fh))
            out += [f"`{f.name}` (+ .ncu-rep for the GUI)", "",
                    "| kernel | us | DRAM rd MB | TB/s | dram% | sm% | occ% | regs | SASS KB | no_inst | top stalls |",
                    "|---|---|---|---|---|---|---|---|---|---|---|"]
            for x in sorted(rr, key=lambda x: -float(x.get("dur_us") or 0))[:10]:
                out.append(f"| {x['kernel'][:50]} | {x['dur_us']} | {x['dram_read_mb']} | {x['dram_tbps']} | {x['dram_pct']} | "
                           f"{x['sm_pct']} | {x['occ_pct']} | {x['regs']} | {x['sass_kb']} | {x['stall_no_instruction']} | "
                           f"{x['top_stalls']} |")
            out.append("")
        gm = {k: v for k, v in (r.get("metrics") or {}).items() if k.startswith("graph_")}
        if gm:
            out += ["Whole replay as one ncu result (one flush, judge-like; per-kernel rows above start cold each): "
                    + ", ".join(f"{k}={v}" for k, v in gm.items()), ""]
        if re.search(r"[._]nsys[._]", r["name"]):
            lines = [ln for ln in (r.get("tail") or "").splitlines() if ln.startswith("replay ") or "METRIC" in ln]
            if lines:
                out += ["```", *lines[-6:], "```", ""]
    out.append("")


def is_profile(name: str) -> bool:
    """ncu / nsys experiments under every naming scheme (x.ncu.y, x.sat.ncu_y, x.sat.nsys_y ...)."""
    return bool(re.search(r"[._](ncu|nsys)[._]", name))


def section_other(rows: dict, out: list):
    """Everything the sections above do not cover: P0 / P4, paired --vs duels (submit decisions), lab probes and
    shell experiments of every phase (VERDICT / METRIC lines), skipped ones excluded."""
    def covered(r):
        n, m = r["name"], r.get("metrics") or {}
        return ("/" in n or ".nearby." in n or is_profile(n) or ".tournament" in n or "incumbent" in m
                or ".calib." in n or (r.get("phase") == "P1" and m.get("judge_speedup")))
    other = [r for r in rows.values() if not covered(r) and r["status"] != "skipped"]
    if not other:
        return
    out += ["## Other results: paired duels, probes, P0 / P4", "",
            "Paired `--vs` runs: speedup = other file's time / this file's time (same process, swapped order, judge "
            "statistics), so > 1 means the first file is faster.", "",
            "| experiment | phase | status | metrics |", "|---|---|---|---|"]
    for r in sorted(other, key=lambda r: (r.get("phase") or "", r["name"])):
        mm = r.get("metrics") or {}
        m = {k: v for k, v in mm.items() if not isinstance(v, (dict, list)) and k not in ("json", "candidate", "problem")}
        if isinstance(mm.get("speedup_ci"), list) and len(mm["speedup_ci"]) == 2:
            m["ci"] = f"[{fmt(mm['speedup_ci'][0], 4)}, {fmt(mm['speedup_ci'][1], 4)}]"
        if isinstance(mm.get("speedup_ci_raw"), list) and len(mm["speedup_ci_raw"]) == 2:
            m["ci_raw"] = f"[{fmt(mm['speedup_ci_raw'][0], 4)}, {fmt(mm['speedup_ci_raw'][1], 4)}]"
        if mm.get("vs"):
            m["vs"] = Path(str(mm["vs"])).name
        out.append(f"| {r['name']} | {r.get('phase', '')} | {r['status']} | " + ", ".join(
            f"{k}={fmt(v, 4) if isinstance(v, float) else v}" for k, v in list(m.items())[:14]) + " |")
    out.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    resdir = open_run(a.run)
    rows = load_rows(resdir)
    out = [f"# H200 rental report: {resdir.name}", "",
           f"{len(rows)} result lines; source {resdir}", ""]
    section_env(resdir, out)
    section_calib(rows, resdir, out)
    section_tournaments(rows, resdir, out)
    section_nearby(rows, resdir, out)
    section_profiles(rows, resdir, out)
    section_other(rows, out)
    section_time(rows, out)
    rep = Path(a.out) if a.out else resdir / "REPORT.md"
    rep.write_text("\n".join(out) + "\n")
    print(f"report: {rep}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
