#!/usr/bin/env python3
"""Per-shape view of one experiment while the batch runs (stdlib only; host or container, rental or local mirror).

usage: python3 h200/peek.py EXPERIMENT [--stamp S | --results DIR]     e.g. attention.sat_mix_vs_r2c_frozen
       python3 h200/peek.py path/to/replica.json
       python3 h200/peek.py --list [--stamp S]                          every experiment so far: status + key metrics
EXPERIMENT may be a tournament file (moe.tournament_sat_hyb/10_hyb_r6_c6big) or a glob; default stamp = newest run.
Columns: ours / other = net us per shape (other = SGLang, or the --vs file in a paired duel); x = paired ratio
(other / ours, > 1 = ours faster); judge columns when the run had --compare.
"""
from __future__ import annotations

import fnmatch
import json
import re
import sys
from pathlib import Path

H200 = Path(__file__).resolve().parent


def newest(results: Path) -> Path:
    runs = sorted((p for p in results.iterdir() if (p / "results.jsonl").exists()), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit(f"no runs under {results}")
    return runs[-1]


def rows(run: Path) -> list[dict]:
    out = []
    for line in (run / "results.jsonl").read_text().splitlines():
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001
            pass
    return out


def show_json(p: Path):
    d = json.loads(p.read_text())
    cmp = (d.get("compare") or {}).get("shapes") or {}
    vs = Path(str(d.get("vs"))).name if d.get("vs") else None
    print(f"{d.get('label')}  status={d.get('status')}  tests={d.get('tests_passed')}/{d.get('tests')}  "
          f"baseline={d.get('baseline_mode')}" + (f"  vs={vs}" if vs else "") + f"  prepare={d.get('prepare_s')}s")
    print(f"{'#':>3} {'shape':<62} {'ours us':>9} {'other us':>9} {'x':>8}  status  checks")
    for s in d.get("shapes_detail", []):
        ck = s.get("checks") or []
        bad = sum(1 for c in ck if isinstance(c, dict) and c.get("ok") is False)
        j = cmp.get(s.get("label")) or {}
        jt = f"  judge ours {j.get('yours_us', j.get('ours_us', ''))}" if j else ""
        print(f"{s.get('index', ''):>3} {str(s.get('label'))[:62]:<62} {(s.get('ours_net_ns') or 0) / 1e3:9.2f} "
              f"{(s.get('baseline_ns') or 0) / 1e3:9.2f} {s.get('speedup') or 0:8.4f}  {s.get('status', ''):<6}  "
              f"{len(ck) - bad}/{len(ck)}{jt}")
    ci = d.get("speedup_ci") or [None, None]
    raw = d.get("speedup_ci_raw")
    print(f"speedup {d.get('speedup')}  ci {ci}" + (f"  ci_raw (unfloored, duel rules) {raw}" if raw else "")
          + f"  failed_shapes={d.get('failed_shapes')}")
    for ld, v in (d.get("loads") or {}).items():
        if isinstance(v, dict):
            print(f"  load {ld:<14} x{v.get('speedup', v.get('ratio', ''))}")
    c = d.get("compare") or {}
    if c.get("judge_speedup") is not None:
        print(f"vs judge: judge x{c.get('judge_speedup')}  ours d% median {c.get('ours_time_median_dpct')}  "
              f"SGLang d% median {c.get('sglang_time_median_dpct')}")
    nb = d.get("nearby") or {}
    if nb.get("geomean_speedup"):
        print(f"nearby geomean x{nb['geomean_speedup']}  min x{nb.get('min_speedup')}")


def main(argv: list[str]):
    stamp, results, args = None, H200 / "results", []
    it = iter(argv)
    for a in it:
        if a == "--stamp":
            stamp = next(it)
        elif a == "--results":
            results = Path(next(it))
        elif a in ("-h", "--help"):
            print(__doc__)
            return 0
        else:
            args.append(a)
    run = results / stamp if stamp else newest(results)
    if not args or args[0] == "--list":
        print(f"run {run}")
        latest = {}
        for r in rows(run):
            latest[r["name"]] = r
        for n, r in latest.items():
            m = {k: v for k, v in (r.get("metrics") or {}).items() if not isinstance(v, (dict, list))
                 and k not in ("json", "candidate", "problem", "baseline_mode", "total_s", "prepare_s")}
            print(f"{r.get('status', ''):<11} {r.get('wall_s', ''):>7}s  {n:<52} "
                  + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in list(m.items())[:8]))
        return 0
    target = args[0]
    if target.endswith(".json") and Path(target).exists():
        show_json(Path(target))
        return 0
    hits = []
    for d in sorted((run / "exp").glob("*")):
        name = d.name
        if fnmatch.fnmatch(name, re.sub(r"[/]", "_", target)) or name == target.replace("/", "_"):
            hits.append(d)
    if not hits:
        raise SystemExit(f"no experiment dir matching {target} in {run / 'exp'}")
    for d in hits:
        js = sorted(d.glob("replica.json"))
        if js:
            show_json(js[0])
        elif (d / "ranking.md").exists():
            print((d / "ranking.md").read_text())
        else:
            print(f"{d.name}: files {[p.name for p in d.iterdir()][:12]} (see logs/{d.name}.log)")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
