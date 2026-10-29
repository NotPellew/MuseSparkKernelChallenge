#!/usr/bin/env python3
"""Summarize rehearsal arms into report.md + summary.json and apply the pre-registered rules (README.md section 4).

  python3 summarize.py <results dir with <arm>[.<tag>]/result.json> [--ref stock] [--det]

Numbers are MEASURED on the shard model unless labelled DERIVED. Rules D1-D7 are fixed in README.md before any data.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_trace  # noqa: E402

CLOCK_MIN_MEDIAN = 1700  # MHz; the box runs a steady ~1830, 1980 is not required


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def load_arms(d):
    arms = {}
    for p in sorted(glob.glob(os.path.join(d, "*", "result.json"))):
        r = json.load(open(p))
        r["dir"] = os.path.dirname(p)
        arms[os.path.basename(r["dir"])] = r
    return arms


def rung_stats(rung):
    """Unprofiled turns only for step time; turn 0 TTFT is the full prefill, later turns hit the radix cache."""
    out = {"c": rung["c"]}
    steps, tt0, ttl, tps = [], [], [], []
    for t in rung["turns"]:
        if not t["profiled"]:
            steps += [(o["wall"] - o["ttft"]) / max(1, o["verify_ct"] or 1) for o in t["outs"]]
        (tt0 if t["turn"] == 0 else ttl).extend(o["ttft"] for o in t["outs"])
        tps.append(len(t["outs"]) * 220 / t["wall"])
    out.update(step_ms=1e3 * med(steps), ttft0_ms=1e3 * med(tt0), ttft_later_ms=1e3 * med(ttl) if ttl else None,
               tok_s=med(tps), accept=med([o["accept_len"] for t in rung["turns"] for o in t["outs"]]))
    return out


def agreement(ra, rb):
    """Same rung of two runs. Turn t of a conversation is comparable only while every earlier turn matched (later
    prompts contain the earlier outputs)."""
    same = comp = 0
    first_div, frac = [], []
    for i in range(min(len(ra["turns"][0]["outs"]), len(rb["turns"][0]["outs"]))):
        for ta, tb in zip(ra["turns"], rb["turns"]):
            a, b = ta["outs"][i]["ids"], tb["outs"][i]["ids"]
            comp += 1
            if a == b:
                same += 1
                continue
            k = next(j for j in range(min(len(a), len(b))) if a[j] != b[j])
            first_div.append(k)
            frac.append(sum(x == y for x, y in zip(a, b)) / max(len(a), 1))
            break
    return {"turns_compared": comp, "turns_identical": same, "identical_frac": same / comp if comp else None,
            "first_divergence_median": med(first_div), "first_divergence_min": min(first_div) if first_div else None}


def clocks(arm_dir, t_from, t_to):
    path = os.path.join(arm_dir, "smi.csv")
    if not os.path.exists(path):
        return {}
    sm = []
    for row in csv.reader(open(path)):
        try:
            sm.append(float(row[1]))
        except (ValueError, IndexError):
            pass
    return {"sm_median": med(sm), "sm_min": min(sm) if sm else None, "samples": len(sm)}


def by_c(rungs):
    return {r["c"]: r for r in rungs}


def fmt(x, f="{:.2f}"):
    return "-" if x is None else f.format(x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--ref", default="stock")
    ap.add_argument("--det", action="store_true", help="determinism job layout (arm.tag dirs, passes)")
    a = ap.parse_args()
    arms = load_arms(a.dir)
    if not arms:
        print("no result.json under", a.dir)
        return 2
    lines = [f"# Serving rehearsal summary: {a.dir}", "", "Labels: MEASURED unless marked DERIVED. Rules: README.md section 4.", ""]
    S = {"arms": {}}
    lines += ["## Arms", "", "| arm | ok | startup s | fast layers | fallback layers | SM clock median / min MHz | error |",
              "|---|---|---|---|---|---|---|"]
    for n, r in arms.items():
        ck = clocks(r["dir"], 0, 0)
        S["arms"][n] = {"ok": r["ok"], "startup_s": r.get("startup_s"), "n_fast": r["n_fast"], "n_fallback": r["n_fallback"],
                        "clock": ck, "rungs": [rung_stats(x) for x in r["rungs"]]}
        lines.append(f"| {n} | {r['ok']} | {fmt(r.get('startup_s'), '{:.0f}')} | {r['n_fast']} | {r['n_fallback']} | "
                     f"{fmt(ck.get('sm_median'), '{:.0f}')} / {fmt(ck.get('sm_min'), '{:.0f}')} | {r.get('error', '')} |")
    valid_clock = all((v["clock"].get("sm_median") or 0) >= CLOCK_MIN_MEDIAN for v in S["arms"].values())
    lines += ["", f"Clock rule (median SM clock >= {CLOCK_MIN_MEDIAN} MHz in every arm): {'PASS' if valid_clock else 'FAIL -> timings INVALID'}", ""]

    ref = arms.get(a.ref)
    lines += ["## Per rung (unprofiled turns)", "", "| arm | c | step ms | ratio vs ref | TTFT turn0 ms | ratio | TTFT later ms | tok/s | accept len |",
              "|---|---|---|---|---|---|---|---|---|"]
    S["ratios"] = {}
    for n, v in S["arms"].items():
        for st in v["rungs"]:
            rr = next((x for x in S["arms"].get(a.ref, {}).get("rungs", []) if x["c"] == st["c"]), None)
            sr = st["step_ms"] / rr["step_ms"] if rr and rr["step_ms"] else None
            tr = st["ttft0_ms"] / rr["ttft0_ms"] if rr and rr["ttft0_ms"] else None
            S["ratios"][f"{n}.c{st['c']}"] = {"step": sr, "ttft0": tr}
            lines.append(f"| {n} | {st['c']} | {fmt(st['step_ms'])} | {fmt(sr, '{:.3f}')} | {fmt(st['ttft0_ms'], '{:.0f}')} | "
                         f"{fmt(tr, '{:.2f}')} | {fmt(st['ttft_later_ms'], '{:.0f}')} | {fmt(st['tok_s'], '{:.0f}')} | {fmt(st['accept'])} |")

    lines += ["", "## Output agreement (token ids, greedy)", "", "| pair | c | turns identical / compared | first divergence (median, min) |",
              "|---|---|---|---|"]
    S["agreement"] = {}
    names = list(arms)
    pairs = [(x, y) for i, x in enumerate(names) for y in names[i + 1:]]
    for x, y in pairs:
        bx, byy = by_c(arms[x]["rungs"]), by_c(arms[y]["rungs"])
        for c in sorted(set(bx) & set(byy)):
            g = agreement(bx[c], byy[c])
            S["agreement"][f"{x}|{y}|c{c}"] = g
            lines.append(f"| {x} vs {y} | {c} | {g['turns_identical']} / {g['turns_compared']} | {fmt(g['first_divergence_median'], '{:.0f}')}, {fmt(g['first_divergence_min'], '{:.0f}')} |")
    for n, r in arms.items():  # in-server repeat after /flush_cache
        for rep in r.get("repeat", []):
            orig = by_c(r["rungs"]).get(rep["c"])
            if orig:
                g = agreement(orig, rep)
                S["agreement"][f"{n}|{n}-repeat|c{rep['c']}"] = g
                lines.append(f"| {n} vs its repeat | {rep['c']} | {g['turns_identical']} / {g['turns_compared']} | {fmt(g['first_divergence_median'], '{:.0f}')}, {fmt(g['first_divergence_min'], '{:.0f}')} |")
        if r["args"].get("passes", 1) > 1:  # passes inside one server: rung list repeated
            rs = r["rungs"]
            for c in sorted({x["c"] for x in rs}):
                same_c = [x for x in rs if x["c"] == c]
                for k in range(1, len(same_c)):
                    g = agreement(same_c[0], same_c[k])
                    S["agreement"][f"{n}|{n}-pass{k}|c{c}"] = g
                    lines.append(f"| {n} pass 0 vs pass {k} | {c} | {g['turns_identical']} / {g['turns_compared']} | {fmt(g['first_divergence_median'], '{:.0f}')}, {fmt(g['first_divergence_min'], '{:.0f}')} |")

    S["profiles"] = {}
    traces = [(n, t) for n, r in arms.items() for t in r.get("traces", [])]
    if traces:
        lines += ["", "## Step split (torch profiler, 24 steps, heuristic buckets; analyze_trace.py)", ""]
        keys = ["moe", "attention", "lm_head", "target_gemm", "target_other", "drafter", "select", "accept", "memcpy", "unattributed", "idle"]
        lines += ["| trace | step ms (profiled) | busy ms | " + " | ".join(keys) + " | non-forward overhead (unprofiled step - busy) |",
                  "|---|---|---|" + "---|" * len(keys) + "---|"]
        for n, t in traces:
            try:
                s = analyze_trace.analyze(t)
            except SystemExit as exc:
                lines.append(f"| {os.path.basename(t)} | analysis failed: {exc} |")
                continue
            m = re.search(r"_c(\d+)(?=[-_.])", os.path.basename(t))  # "<prefix>-<id>-TP-0.trace.json.gz", id = <arm>_p0_c16
            c = int(m.group(1)) if m else None
            st = next((x for x in S["arms"][n]["rungs"] if x["c"] == c), None)
            nfo = (st["step_ms"] - s["busy_us_median"] / 1e3) if st else None
            s["non_forward_overhead_ms"] = nfo
            s["non_forward_share"] = nfo / st["step_ms"] if st else None
            S["profiles"][f"{n}.c{c}"] = s
            lines.append(f"| {n} c={c} | {s['step_us_median'] / 1e3:.2f} | {s['busy_us_median'] / 1e3:.2f} | "
                         + " | ".join(f"{100 * s['bucket_share'][k]:.1f}%" for k in keys)
                         + f" | {fmt(nfo)} ms ({fmt(100 * s['non_forward_share'] if s['non_forward_share'] is not None else None, '{:.0f}')} %) |")
        lines += ["", "lm_head: vocab 202048 at TP1 is 8x one rank's head shard; DERIVED per-rank lm_head ~ measured / 8 "
                  "(the head GEMM is weight-bandwidth bound at these T)."]
    with open(os.path.join(a.dir, "report.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(a.dir, "summary.json"), "w") as fh:
        json.dump(S, fh, indent=1, default=str)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
