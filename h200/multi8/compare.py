#!/usr/bin/env python3
"""Diff a stock bench against a patched bench, and check the judge's gates.

    python3 h200/multi8/compare.py --stock results/<stamp>_stock --patch results/<stamp>_patch
    python3 h200/multi8/compare.py --stock A/bench --patch B/bench --out comparison.json
    python3 h200/multi8/compare.py --stock A --patch B --print-divergences 3

Both arguments may be a run dir (containing bench/) or a bench dir (containing c<N>_rep<R>.jsonl).

What it reports, per rung (c) and overall:
  * exact-token match rate: requests whose 220-token answer is byte-identical to stock's, and the position of the
    first divergence (conversation, turn, character offset) when it is not. This is the gate that can zero a patch
    (serving/RULES.md: "your answers must match stock's").
  * exactly-220 compliance on both sides.
  * throughput ratio tok/s(patch)/tok/s(stock) - the score.
  * TTFT p50/p90 ratio - must be <= 2.00x at each load to count; per-user token-rate ratio - must be >= 1.00x for the
    rung to be credited at stock's interactivity (serving/RECON_2026-10-27.md §1.1).

Exit codes: 0 = every gate passes, 1 = at least one gate fails (or --strict: any mismatch at all), 2 = usage.

Measured on the same node, same client, same seed, greedy sampling: the only variable is the SGLang build.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

GATE_TTFT = 2.0          # serving/RULES.md: TTFT <= 2x stock at each load
GATE_MATCH = 1.0         # answers must match stock's
TARGET_TOKENS = 220


def resolve_bench_dir(p: str) -> str:
    if os.path.isdir(os.path.join(p, "bench")):
        return os.path.join(p, "bench")
    if os.path.isdir(p) and any(f.startswith("c") and f.endswith(".jsonl") for f in os.listdir(p)):
        return p
    sys.exit(f"compare: {p} is neither a run dir with bench/ nor a bench dir with c<N>_rep<R>.jsonl")


def load_rung(path: str) -> tuple[dict[tuple[int, int], dict], dict | None]:
    """Returns {(conv, turn): record} and the summary line of one c<N>_rep<R>.jsonl."""
    recs: dict[tuple[int, int], dict] = {}
    summary = None
    last = None
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            if o.get("summary"):
                summary = o
            elif o.get("text_only"):
                if last is None:
                    continue
                last["text"] = o.get("text", "")
            else:
                last = o
                recs[(int(o["conv"]), int(o["turn"]))] = o
    return recs, summary


def rung_files(d: str) -> dict[tuple[int, int], str]:
    out = {}
    for f in sorted(os.listdir(d)):
        if not (f.startswith("c") and f.endswith(".jsonl")) or f == ".warmup.jsonl":
            continue
        stem = f[:-6]                      # c16_rep2
        try:
            c, r = stem.split("_rep")
            out[(int(c[1:]), int(r))] = os.path.join(d, f)
        except ValueError:
            continue
    return out


def common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def snippet(s: str, at: int, width: int = 48) -> str:
    return repr(s[max(0, at - width):at + width])


def ratio(a, b):
    if a is None or b in (None, 0):
        return None
    return a / b


def pct(x: float | None) -> str:
    return "  n/a" if x is None else f"{x * 100:6.1f}%"


def xratio(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f}x"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stock", required=True)
    ap.add_argument("--patch", required=True)
    ap.add_argument("--out", default="", help="write the full comparison here (default: <patch>/comparison.json)")
    ap.add_argument("--min-match", type=float, default=GATE_MATCH,
                    help=f"required exact-answer match rate (default {GATE_MATCH:.2f})")
    ap.add_argument("--ttft-gate", type=float, default=GATE_TTFT,
                    help=f"max TTFT ratio per rung (default {GATE_TTFT:.2f}, the judge's rule)")
    ap.add_argument("--user-gate", type=float, default=0.90,
                    help="per-user token-rate ratio below which a rung fails (default 0.90; 1.00 is only a warning)")
    ap.add_argument("--print-divergences", type=int, default=5)
    ap.add_argument("--json", action="store_true", help="print the comparison JSON instead of the table")
    ap.add_argument("--lenient", action="store_true", help="report gate failures but exit 0")
    args = ap.parse_args()

    sd, pd = resolve_bench_dir(args.stock), resolve_bench_dir(args.patch)
    sf, pf = rung_files(sd), rung_files(pd)
    common = sorted(set(sf) & set(pf))
    if not common:
        sys.exit(f"compare: no c<N>_rep<R>.jsonl present in both {sd} and {pd}")

    per_rung: list[dict] = []
    divergences: list[dict] = []
    tok_counts: dict[str, int] = {"stock_bad": 0, "patch_bad": 0, "stock_ok": 0, "patch_ok": 0}
    for (c, rep) in common:
        s_recs, s_sum = load_rung(sf[(c, rep)])
        p_recs, p_sum = load_rung(pf[(c, rep)])
        keys = sorted(set(s_recs) & set(p_recs))
        missing = len(set(s_recs) ^ set(p_recs))
        matched = 0
        for k in keys:
            s, p = s_recs[k], p_recs[k]
            if s.get("n_out") == TARGET_TOKENS:
                tok_counts["stock_ok"] += 1
            else:
                tok_counts["stock_bad"] += 1
            if p.get("n_out") == TARGET_TOKENS:
                tok_counts["patch_ok"] += 1
            else:
                tok_counts["patch_bad"] += 1
            if s.get("text", "") == p.get("text", ""):
                matched += 1
            elif len(divergences) < 10_000:
                at = common_prefix_len(s.get("text", ""), p.get("text", ""))
                divergences.append({"c": c, "rep": rep, "conv": k[0], "turn": k[1], "char": at,
                                    "stock": snippet(s.get("text", ""), at),
                                    "patch": snippet(p.get("text", ""), at)})
        per_rung.append({
            "c": c, "rep": rep, "requests": len(keys), "unpaired": missing,
            "matched": matched, "match_rate": (matched / len(keys)) if keys else None,
            "tok_s_stock": (s_sum or {}).get("tok_s"), "tok_s_patch": (p_sum or {}).get("tok_s"),
            "throughput_ratio": ratio((p_sum or {}).get("tok_s"), (s_sum or {}).get("tok_s")),
            "ttft_p50_stock": (s_sum or {}).get("ttft_p50"), "ttft_p50_patch": (p_sum or {}).get("ttft_p50"),
            "ttft_p50_ratio": ratio((p_sum or {}).get("ttft_p50"), (s_sum or {}).get("ttft_p50")),
            "ttft_p90_stock": (s_sum or {}).get("ttft_p90"), "ttft_p90_patch": (p_sum or {}).get("ttft_p90"),
            "ttft_p90_ratio": ratio((p_sum or {}).get("ttft_p90"), (s_sum or {}).get("ttft_p90")),
            "user_rate_ratio": ratio((p_sum or {}).get("user_rate_p50"), (s_sum or {}).get("user_rate_p50")),
            "accept_stock": (s_sum or {}).get("accept_len_p50"),
            "accept_patch": (p_sum or {}).get("accept_len_p50"),
            "errors_stock": (s_sum or {}).get("errors"), "errors_patch": (p_sum or {}).get("errors"),
            "ctx_p50": (s_sum or {}).get("ctx_p50"),
        })

    # per-concurrency medians (the judge's rungs are the c values, reps are repeats of the same load)
    by_c: dict[int, dict] = {}
    for c in sorted({r["c"] for r in per_rung}):
        rs = [r for r in per_rung if r["c"] == c]
        def med(key):
            vals = [r[key] for r in rs if r[key] is not None]
            return statistics.median(vals) if vals else None
        by_c[c] = {
            "c": c, "reps": len(rs),
            "requests": sum(r["requests"] for r in rs),
            "match_rate": (sum(r["matched"] for r in rs) / sum(r["requests"] for r in rs)) if sum(r["requests"] for r in rs) else None,
            "throughput_ratio": med("throughput_ratio"),
            "ttft_p50_ratio": med("ttft_p50_ratio"), "ttft_p90_ratio": med("ttft_p90_ratio"),
            "user_rate_ratio": med("user_rate_ratio"),
            "tok_s_stock": med("tok_s_stock"), "tok_s_patch": med("tok_s_patch"),
            "accept_stock": med("accept_stock"), "accept_patch": med("accept_patch"),
            "ctx_p50": med("ctx_p50"),
        }

    total_req = sum(r["requests"] for r in per_rung)
    total_match = sum(r["matched"] for r in per_rung)
    overall = {
        "requests": total_req, "matched": total_match,
        "match_rate": (total_match / total_req) if total_req else None,
        "unpaired": sum(r["unpaired"] for r in per_rung),
        "throughput_ratio": statistics.median([r["throughput_ratio"] for r in per_rung if r["throughput_ratio"]]) if any(r["throughput_ratio"] for r in per_rung) else None,
        "tokens": tok_counts,
    }
    gates, warnings = [], []
    if overall["match_rate"] is None or overall["match_rate"] < args.min_match:
        gates.append(f"answers: match rate {pct(overall['match_rate'])} < {args.min_match:.1%}")
    if tok_counts["stock_bad"] or tok_counts["patch_bad"]:
        gates.append(f"exactly-220: stock {tok_counts['stock_bad']} bad, patch {tok_counts['patch_bad']} bad")
    for c, r in by_c.items():
        if r["ttft_p50_ratio"] is not None and r["ttft_p50_ratio"] > args.ttft_gate:
            gates.append(f"c={c}: TTFT p50 {xratio(r['ttft_p50_ratio'])} > {args.ttft_gate:.2f}x")
        if r["ttft_p90_ratio"] is not None and r["ttft_p90_ratio"] > args.ttft_gate:
            gates.append(f"c={c}: TTFT p90 {xratio(r['ttft_p90_ratio'])} > {args.ttft_gate:.2f}x")
        if r["user_rate_ratio"] is not None and r["user_rate_ratio"] < args.user_gate:
            gates.append(f"c={c}: per-user rate {xratio(r['user_rate_ratio'])} < {args.user_gate:.2f}x")
        elif r["user_rate_ratio"] is not None and r["user_rate_ratio"] < 0.999:
            warnings.append(f"c={c}: per-user rate {xratio(r['user_rate_ratio'])} < stock (may cost score at this rung)")
    if overall["unpaired"]:
        gates.append(f"{overall['unpaired']} request(s) present on one side only")

    out = {"stock": sd, "patch": pd, "overall": overall, "per_concurrency": list(by_c.values()),
           "per_rung": per_rung, "divergences": divergences[:200], "gates": gates, "warnings": warnings,
           "passed": not gates}
    out_path = args.out or os.path.join(pd, "comparison.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"stock: {sd}\npatch: {pd}\n")
        print(f"{'c':>3} {'reps':>4} {'reqs':>5} {'match':>7} {'tok/s st':>9} {'tok/s pa':>9} {'thru':>7} "
              f"{'ttft50':>7} {'ttft90':>7} {'user':>6} {'acc st':>7} {'acc pa':>7} {'ctx':>6}")
        for c in sorted(by_c):
            r = by_c[c]
            print(f"{c:>3} {r['reps']:>4} {r['requests']:>5} {pct(r['match_rate']):>7} "
                  f"{(r['tok_s_stock'] or 0):>9.1f} {(r['tok_s_patch'] or 0):>9.1f} "
                  f"{xratio(r['throughput_ratio']):>7} {xratio(r['ttft_p50_ratio']):>7} "
                  f"{xratio(r['ttft_p90_ratio']):>7} {xratio(r['user_rate_ratio']):>6} "
                  f"{str(r['accept_stock']):>7} {str(r['accept_patch']):>7} {str(r['ctx_p50']):>6}")
        print(f"\noverall: {overall['matched']}/{overall['requests']} answers identical "
              f"({pct(overall['match_rate']).strip()}), median throughput {xratio(overall['throughput_ratio'])}")
        if divergences:
            print("\nfirst divergences (character offset into the answer):")
            for d in sorted(divergences, key=lambda x: (x["c"], x["conv"], x["turn"]))[:args.print_divergences]:
                print(f"  c={d['c']} conv={d['conv']} turn={d['turn']} @char {d['char']}\n"
                      f"    stock {d['stock']}\n    patch {d['patch']}")
        if warnings:
            print("\nwarnings:")
            for w in warnings:
                print(f"  - {w}")
        if gates:
            print("\nGATES FAILED:")
            for g in gates:
                print(f"  - {g}")
        else:
            print("\nall gates pass (answers identical, exactly 220 tokens, TTFT <= 2x)")
        print(f"\nfull comparison: {out_path}")
    if gates and not args.lenient:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
