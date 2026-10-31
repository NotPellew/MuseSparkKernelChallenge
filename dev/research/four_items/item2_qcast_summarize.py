#!/usr/bin/env python3
"""Aggregates item2_qcast_results.csv into the tables of item2_qcast_emulation_2026-10-31.md (prints markdown)."""
import csv, sys, collections, statistics
from pathlib import Path
src = Path(__file__).with_name("item2_qcast_results.csv")
rows = list(csv.DictReader(open(src)))
F = lambda r, k: float(r[k])
probs = ["attention_decode", "decode_layer", "prefill_layer"]
settings = list(dict.fromkeys(r["setting"] for r in rows))
print("## verdict counts (cells = shape x seed x setting)\n")
print("| problem | cells | FAIL | SPEC-LIMIT | WATCH | ok | non-finite | max ours/ref_e4m3 (vs gold) |\n|---|---|---|---|---|---|---|---|")
for p in probs:
    rs = [r for r in rows if r["problem"] == p]
    c = collections.Counter(r["verdict"] for r in rs)
    nf = sum(1 for r in rs if any(r[f"fin_{v}"] == "False" for v in ("ours_f16", "ours_q8_dir", "ours_q8_dbl")))
    print(f"| {p} | {len(rs)} | {c['FAIL']} | {c['SPEC-LIMIT']} | {c['WATCH']} | {c['ok']} | {nf} | {max(F(r,'ratio_ours_over_ref') for r in rs):.3f} |")
for p in probs:
    for grp, f in ([("q_len 1", lambda r: r["q_len"] == "1"), ("q_len 8", lambda r: r["q_len"] == "8")] if p != "prefill_layer" else [("q_len 753/16384", lambda r: True)]):
        rs = [r for r in rows if r["problem"] == p and f(r)]
        if not rs: continue
        print(f"\n### {p}, {grp}: err vs FP32 gold (median over shapes x seeds) and ours/ref_e4m3 ratio (min..max)\n")
        print("| setting | ref_e4m3 | sgl_like | ours worst | ratio ours/ref med | ratio min..max | ours_j > tol cells | verdicts |\n|---|---|---|---|---|---|---|---|")
        for s in settings:
            x = [r for r in rs if r["setting"] == s]
            wv = collections.Counter(r["worst_variant"] for r in x).most_common(1)[0][0]
            ra = [F(r, "ratio_ours_over_ref") for r in x]
            ours = [F(r, f"g_{r['worst_variant']}") for r in x]
            c = collections.Counter(r["verdict"] for r in x)
            print(f"| {s} | {statistics.median(F(r,'g_ref_e4m3') for r in x):.2e} | {statistics.median(F(r,'g_sgl_like') for r in x):.2e} | {statistics.median(ours):.2e} ({wv}) | {statistics.median(ra):.3f} | {min(ra):.3f}..{max(ra):.3f} | {sum(r['over_tol']=='True' for r in x)}/{len(x)} | {dict(c)} |")
print("\n## all variants, max over cells of err_vs_gold / err(ref_e4m3 vs gold)\n")
print("| problem | q_len | sgl_like | ours_f16 | ours_q8_dir | ours_q8_dbl | fa3fb_triton |\n|---|---|---|---|---|---|---|")
for p in probs:
    for L in sorted({r["q_len"] for r in rows if r["problem"] == p}, key=int):
        x = [r for r in rows if r["problem"] == p and r["q_len"] == L]
        m = lambda v: max(F(r, f"g_{v}") / F(r, "g_ref_e4m3") for r in x)
        print(f"| {p} | {L if int(L) <= 8 else 'prefill'} | " + " | ".join(f"{m(v):.3f}" for v in ("sgl_like", "ours_f16", "ours_q8_dir", "ours_q8_dbl", "fa3fb_triton")) + " |")
print("\n## max |qn| seen (the saturation bound is 8 < 448):", max(F(r, "qmax") for r in rows))
print("\n## WATCH / own-normal growth: max ours/own-normal vs max ref_e4m3/ref-normal, per setting\n")
print("| setting | max ours/own normal | max ref_e4m3/ref normal |\n|---|---|---|")
for s in settings:
    x = [r for r in rows if r["setting"] == s]
    print(f"| {s} | {max(F(r,'watch_own_normal') for r in x):.2f} | {max(F(r,'watch_ref_normal') for r in x):.2f} |")
print("\n## cells over tolerance / FAIL / WATCH examples")
for v in ("FAIL", "SPEC-LIMIT", "WATCH"):
    x = [r for r in rows if r["verdict"] == v]
    print(f"\n{v}: {len(x)} cells")
    for r in sorted(x, key=lambda r: -F(r, "ratio_ours_over_ref"))[:6]:
        print(f"  {r['problem']} {r['shape']} seed{r['seed']} {r['setting']}: ours({r['worst_variant']})={F(r,'g_'+r['worst_variant']):.2e} ref_e4m3={F(r,'g_ref_e4m3'):.2e} ratio={F(r,'ratio_ours_over_ref'):.3f} tol={F(r,'tol'):.3f} own-normal x{F(r,'watch_own_normal'):.1f} ref-normal x{F(r,'watch_ref_normal'):.1f}")
