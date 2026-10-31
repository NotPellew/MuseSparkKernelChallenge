#!/usr/bin/env python3
"""Window C: the run-validity rule of study (c) (dev/research/power_cap_2026-10-30/c_falsifier.md section 2.3) as code.

  python3 lockvalid.py probe DIR --lock 1400 [--out verdict.json]   # the D2 probe: one arm dir <DIR>/ourswgs/
  python3 lockvalid.py pair  DIR --lock 1400 [--out verdict.json]   # the pair: <DIR>/ourswgs/ and <DIR>/stock/
Reads <DIR>/<arm>/smi.csv (rehearse.py: timestamp, clocks.sm, clocks.mem, power.draw, temperature.gpu, utilization.gpu,
memory.used, throttle reasons; 500 ms; UTC, aligned with result.json "t0" / turn "t_start") and <DIR>/<arm>/result.json.

busy = a sample inside a turn interval [t_start, t_start + wall] of a decision rung (default 16, 32) with utilization.gpu >= 50.
Idle samples never make a check pass. Rules (c section 2.3, unchanged; every one must hold on EVERY arm; one failure = INVALID):
  lock      every busy sample has SM clock == --lock (pooled and per rung)
  power     every busy sample < 700 W (a median below 700 is not enough)
  swcap     reason bit 0x4 in <= 1 % of busy samples per rung and pooled; ZERO in the profiled turns (pair mode)
  slowdown  no bit 0x8 / 0x20 / 0x40 / 0x80 (HW slowdown, SW / HW thermal, HW power brake) in any busy sample
  coverage  pair: >= 100 pooled busy samples per arm and >= 10 busy samples in the profiled turn of every arm / rung;
            probe: >= 100 pooled busy samples (run 4 turns of c32)
  serving   result.json ok == true (and rc 0); ourswgs (probe AND pair): n_fast >= 1 and n_fallback == 0; pair mode, stock: n_fast == 0
The memory clock is reported (min / max), and a value other than --mem is a WARN, not a validity failure (not in c's table).
Exit: 0 whenever a verdict was computed (VALID or INVALID is a RESULT, not a job failure), 2 when the input cannot be read,
4 with --strict and INVALID. The last stdout line is "LOCKVALID <mode> <VALID|INVALID> lock=<MHz> reasons=<...>".
Written by the window-C builder (Sonnet 5.5), 2026-10-31. Tested by test_lockvalid.py (synthetic arms + the real 1830 rehearsal as a
negative control). Nothing here has run on the box.
"""
import argparse
import datetime
import json
import os
import statistics
import sys

POWER_CAP_W = 700.0
OTHER_SLOWDOWN_MASK = 0x8 | 0x20 | 0x40 | 0x80
SWCAP = 0x4


def parse_smi(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            f = [x.strip() for x in line.strip().split(",")]
            if len(f) < 8:
                continue
            try:
                ts = datetime.datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=datetime.timezone.utc).timestamp()
                rows.append(dict(ts=ts, sm=int(float(f[1])), mem=int(float(f[2])), pw=float(f[3]), temp=float(f[4]),
                                 util=float(f[5]), reasons=int(f[7], 16)))
            except ValueError:
                continue  # a header or a torn line at the tail
    return rows


def summ(vals):
    return dict(min=min(vals), med=statistics.median(vals), max=max(vals)) if vals else None


def arm_report(armdir, lock, rungs, mode, arm):
    """-> (report dict, list of failure strings)"""
    fails = []
    try:
        res = json.load(open(os.path.join(armdir, "result.json")))
        smi = parse_smi(os.path.join(armdir, "smi.csv"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"LOCKVALID {mode} UNREADABLE {armdir}: {e}")
    if not smi:
        raise SystemExit(f"LOCKVALID {mode} UNREADABLE {armdir}: smi.csv has no parsable samples")
    turns = []  # (c, profiled, t0, t1)
    for rg in res.get("rungs", []):
        if rg.get("c") in rungs:
            for t in rg.get("turns", []):
                turns.append((rg["c"], bool(t.get("profiled")), t["t_start"], t["t_start"] + t["wall"]))
    if not turns:
        fails.append(f"no turn of rung(s) {sorted(rungs)} in result.json")
    per = {c: dict(busy=[], prof=[]) for c in rungs}
    for s in smi:
        for c, prof, t0, t1 in turns:
            if t0 <= s["ts"] <= t1 and s["util"] >= 50:
                per[c]["busy"].append(s)
                if prof:
                    per[c]["prof"].append(s)
                break
    pooled = [s for c in per for s in per[c]["busy"]]

    def stats(ss):
        n = len(ss)
        return dict(n=n, sm=summ([s["sm"] for s in ss]), mem=summ([s["mem"] for s in ss]), power=summ([s["pw"] for s in ss]),
                    temp=summ([s["temp"] for s in ss]), cap_frac=(sum(1 for s in ss if s["reasons"] & SWCAP) / n if n else None),
                    cap_n=sum(1 for s in ss if s["reasons"] & SWCAP),
                    reasons=sorted({hex(s["reasons"] & ~0x3) for s in ss if s["reasons"] & ~0x3}),
                    off_lock_n=sum(1 for s in ss if s["sm"] != lock), over_700_n=sum(1 for s in ss if s["pw"] >= POWER_CAP_W),
                    other_slow_n=sum(1 for s in ss if s["reasons"] & OTHER_SLOWDOWN_MASK))

    rep = dict(arm=arm, ok=res.get("ok"), rc=res.get("rc"), n_fast=res.get("n_fast"), n_fallback=res.get("n_fallback"),
               pooled=stats(pooled), rungs={}, profiled={})
    for c in sorted(per):
        rep["rungs"][c] = stats(per[c]["busy"])
        if mode == "pair":
            rep["profiled"][c] = stats(per[c]["prof"])
    # --- rules
    if res.get("ok") is not True or res.get("rc") not in (0, None):
        fails.append(f"serving: result.json ok={res.get('ok')} rc={res.get('rc')}")
    # KernelLab fix 1 (20261031-0135 review): the probe is ourswgs too, so it needs the same fast-path proof as the pair; without it a probe that
    # silently ran the fallback path could read VALID.
    if arm == "ourswgs" and not ((res.get("n_fast") or 0) >= 1 and (res.get("n_fallback") or 0) == 0):
        fails.append(f"serving: ourswgs n_fast={res.get('n_fast')} n_fallback={res.get('n_fallback')}")
    if mode == "pair" and arm == "stock" and (res.get("n_fast") or 0) != 0:
        fails.append(f"serving: stock arm has {res.get('n_fast')} fast layers")
    groups = [("pooled", rep["pooled"])] + [(f"c{c}", rep["rungs"][c]) for c in sorted(per)]
    for name, st in groups:
        if st["n"] == 0:
            fails.append(f"{name}: no busy sample")
            continue
        if st["off_lock_n"]:
            fails.append(f"lock: {name} has {st['off_lock_n']}/{st['n']} busy samples off {lock} MHz (SM {st['sm']['min']}-{st['sm']['max']})")
        if st["over_700_n"]:
            fails.append(f"power: {name} has {st['over_700_n']}/{st['n']} busy samples >= {POWER_CAP_W:.0f} W (max {st['power']['max']})")
        if st["cap_frac"] > 0.01:
            fails.append(f"swcap: {name} 0x4 in {st['cap_n']}/{st['n']} = {100 * st['cap_frac']:.1f} % of busy samples (> 1 %)")
        if st["other_slow_n"]:
            fails.append(f"slowdown: {name} has {st['other_slow_n']} busy samples with a slowdown bit (reasons {st['reasons']})")
    if rep["pooled"]["n"] < 100:
        fails.append(f"coverage: {rep['pooled']['n']} pooled busy samples (< 100)")
    if mode == "pair":
        for c in sorted(per):
            p = rep["profiled"][c]
            if p["n"] < 10:
                fails.append(f"coverage: c{c} profiled turn has {p['n']} busy samples (< 10)")
            elif p["cap_n"]:
                fails.append(f"swcap: c{c} profiled turn has {p['cap_n']} samples with 0x4 (must be zero)")
    mem = rep["pooled"]["mem"]
    rep["mem_warn"] = bool(mem and (mem["min"] != mem["max"] or mem["min"] != 3201))
    return rep, fails


def fmt(rep):
    out = [f"  arm {rep['arm']}: ok={rep['ok']} rc={rep['rc']} n_fast={rep['n_fast']} n_fallback={rep['n_fallback']}"]
    rows = [("pooled", rep["pooled"])] + [(f"c{c}", st) for c, st in rep["rungs"].items()] + \
           [(f"c{c} profiled", st) for c, st in rep["profiled"].items()]
    for name, st in rows:
        if not st["n"]:
            out.append(f"    {name:14s} n=0")
            continue
        out.append(f"    {name:14s} n={st['n']:4d}  SM {st['sm']['min']}/{st['sm']['med']:.0f}/{st['sm']['max']}  mem {st['mem']['min']}-{st['mem']['max']}"
                   f"  W {st['power']['min']:.0f}/{st['power']['med']:.0f}/{st['power']['max']:.0f}  T {st['temp']['min']:.0f}/{st['temp']['med']:.0f}/{st['temp']['max']:.0f}"
                   f"  0x4 {st['cap_n']}/{st['n']}  reasons {st['reasons']}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("mode", choices=("probe", "pair"))
    ap.add_argument("dir")
    ap.add_argument("--lock", type=int, required=True, help="the SM clock the host lock was set to (1400, or 1300 on the step-down)")
    ap.add_argument("--rungs", default=None, help="decision rungs (default: probe 32, pair 16,32)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    rungs = {int(x) for x in (a.rungs or ("32" if a.mode == "probe" else "16,32")).split(",")}
    arms = ["ourswgs"] if a.mode == "probe" else ["ourswgs", "stock"]
    reps, allfails = {}, []
    for arm in arms:
        rep, fails = arm_report(os.path.join(a.dir, arm), a.lock, rungs, a.mode, arm)
        reps[arm] = rep
        allfails += [f"{arm}: {f}" for f in fails]
        print(fmt(rep))
    verdict = "INVALID" if allfails else "VALID"
    doc = dict(mode=a.mode, lock=a.lock, rungs=sorted(rungs), verdict=verdict, failures=allfails, arms=reps,
               mem_warn=any(r["mem_warn"] for r in reps.values()),
               rules="c_falsifier.md section 2.3 (busy = turn interval and util >= 50; strict < 700 W; 0x4 <= 1 %; zero in profiled turns)")
    if a.out:
        with open(a.out + ".tmp", "w") as fh:
            json.dump(doc, fh, indent=1, default=str)
        os.replace(a.out + ".tmp", a.out)
    for f in allfails:
        print("  FAIL", f)
    if doc["mem_warn"]:
        print("  WARN memory clock is not a constant 3201 in the busy samples")
    print(f"LOCKVALID {a.mode} {verdict} lock={a.lock} reasons={len(allfails)}")
    sys.exit(4 if (a.strict and verdict == "INVALID") else 0)


if __name__ == "__main__":
    main()
