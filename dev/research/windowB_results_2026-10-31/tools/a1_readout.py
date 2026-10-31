#!/usr/bin/env python3
"""A1 pre-registered readout (h200/spec/a1/README.md rules 1-5), numbers copied from h200/results/a1_attn_stamps/table.txt by regex.
The stamped table is an ORDERING / phase map, NOT an additive decomposition of the uninstrumented time (instrumentation effect > 0.3 us)."""
import json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
T = (ROOT / "h200/results/a1_attn_stamps/table.txt").read_text().split("\n## ")
out = {}
for blk in T:
    blk = blk if blk.startswith("## ") else "## " + blk
    m = re.match(r"## (sd1|sv1)", blk)
    if not m: continue
    sh = m.group(1)
    d = {"steps": {}}
    for p in (1, 2):
        mm = re.search(rf"p{p}: net hard3\s+([\d.]+) .*?\| net stamped\s+([\d.]+) .*?\| instrumentation effect ([+-][\d.]+) us \| device span\s+([\d.]+) .*?\| critical-CTA chain sum\s+([\d.]+) .*?\| tile 12->13\s+([\d.]+)", blk)
        d[f"p{p}"] = dict(net_hard3=float(mm[1]), net_stamped=float(mm[2]), instr_effect=float(mm[3]), device_span=float(mm[4]), chain_sum=float(mm[5]), tile_12_13=float(mm[6]))
        ident = re.search(rf"outputs: (\{{.*?\}})", blk.split(f"p{p}:")[1]); d[f"p{p}"]["ident"] = json.loads(ident[1])
    for line in blk.splitlines():
        s = re.match(r"\s{3}(\S.*?)\s{2,}([\d.]+) \[[\d., ]+\] \|\s+([\d.]+) \[[\d., ]+\] \|\s+([\d.]+)%", line)
        if s: d["steps"][s[1].strip()] = dict(p1=float(s[2]), p2=float(s[3]), pct=float(s[4]))
    out[sh] = d
L = ["# A1 pre-registered readout (MEASURED; script tools/a1_readout.py; source h200/results/a1_attn_stamps/table.txt)", "",
     "ORDERING / PHASE MAP of a STAMPED build; NOT an additive decomposition of the uninstrumented time. P1/P2 = the two processes.", ""]
for sh, d in out.items():
    L.append(f"## {sh}")
    L.append(f"- Rule 1 reproducibility (process 1 vs 2 medians of the critical CTA; ok = |diff| <= 0.05 us or <= 15 %, steps >= 0.1 us):")
    bad = []
    for k, v in d["steps"].items():
        big = max(v["p1"], v["p2"]) >= 0.1
        diff = abs(v["p1"] - v["p2"])
        if big and not (diff <= 0.05 or diff <= 0.15 * max(v["p1"], v["p2"])):
            bad.append((k, v["p1"], v["p2"]))
    L.append(f"  - steps >= 0.1 us: {sum(1 for v in d['steps'].values() if max(v['p1'], v['p2']) >= 0.1)}; failing: {bad if bad else 'none'}")
    L.append(f"- Instrumentation effect (stamped net - hard3 net): p1 {d['p1']['instr_effect']:+.3f} us, p2 {d['p2']['instr_effect']:+.3f} us -> {'> 0.3 us: in-tile shares are PERTURBED' if max(abs(d['p1']['instr_effect']), abs(d['p2']['instr_effect'])) > 0.3 else '<= 0.3 us'}")
    for p in (1, 2):
        i = d[f"p{p}"]["ident"]
        ok = i["ref_ok_hard3"] and i["ref_ok_stamped"] and i["max_abs_hard3_vs_stamped"] <= 2 * i["max_abs_hard3_vs_hard3"] + 0.0
        L.append(f"- Rule 2 output identity p{p}: ref ok hard3/stamped {i['ref_ok_hard3']}/{i['ref_ok_stamped']}; max|h3-stamped| {i['max_abs_hard3_vs_stamped']:.3g} vs max|h3-h3| {i['max_abs_hard3_vs_hard3']:.3g} -> {'PASS' if ok else 'FAIL'}")
    st = d["steps"]
    if sh == "sd1":
        comp = ["T3 Q.K mma (+ K cvt)", "T4 softmax (mask, max, exp, sum)", "T5 P.V (V frags + mma)"]
        fin = ["finalize: acquire fence", "finalize: gate+workspace loads", "finalize: normalize / gate math", "finalize: stores issued (pass loop end)", "finalize: reset + end"]
        mathk = "finalize: normalize / gate math"; waitk = ["page_wait_barrier", "first_kv_residual_wait", "request wait / last-CTA detect (counter atomic)"]
        tile = [k for k in st if k.startswith("T")]
    else:
        comp = ["T4 QK wgmma wait", "T5 mask / offset", "T6 exp+pack P half 0", "T7 PV0 fence+sync+issue, exp+pack half 1", "T8 PV1 issue + wgmma wait (PV landed)"]
        fin = ["finalize slice: workspace+gate loads", "finalize slice: normalize / gate math", "finalize slice: stores issued", "finalize: counter reset + end"]
        mathk = "finalize slice: normalize / gate math"; waitk = ["page_wait_barrier", "first_kv_residual_wait", "request wait (all splits' merges)"]
        tile = [k for k in st if k.startswith("T")]
    for p in ("p1", "p2"):
        cs = sum(st[k][p] for k in comp)
        L.append(f"- Rule 3 lane (a) {p}: compute steps ({' + '.join(k.split()[0] for k in comp)}) = {cs:.3f} us (< 0.4 closes the lane: {'closed' if cs < 0.4 else 'NOT closed'}); tile 12->13 = {d[p]['tile_12_13']:.3f} us; largest tile step {max(((st[k][p], k) for k in tile))[1]} = {max(st[k][p] for k in tile):.3f} us = {100*max(st[k][p] for k in tile)/d[p]['tile_12_13']:.0f} % of the tile ({'>= 50 %: that step is the target' if max(st[k][p] for k in tile)/d[p]['tile_12_13'] >= .5 else '< 50 %: no single-step target'})")
    for p in ("p1", "p2"):
        fs = sum(st[k][p] for k in fin)
        L.append(f"- Rule 4 lane (b) {p}: finalize steps 4->5 (post-atomic: {len(fin)} steps) = {fs:.3f} us; math step = {st[mathk][p]:.3f} us ({'< 0.15' if st[mathk][p] < .15 else '>= 0.15'} us); request wait = {st[waitk[2]][p]:.3f} us (the ~1.3 us claim is not directly comparable: wait + finalize = {fs + st[waitk[2]][p]:.3f})")
    p = "p1"
    waits = sum(st[k][p] for k in waitk)
    L.append(f"- Rule 5 chain ({p}): critical-CTA chain sum {d[p]['chain_sum']:.3f} us vs hard3 net {d[p]['net_hard3']:.3f} us (stamped net {d[p]['net_stamped']:.3f}); waits = page_wait_barrier + first_kv_residual_wait + request wait = {waits:.3f} us = {100*waits/d[p]['chain_sum']:.0f} % of the chain; request wait alone {100*st[waitk[2]][p]/d[p]['chain_sum']:.0f} %; tile 12->13 {100*d[p]['tile_12_13']/d[p]['chain_sum']:.0f} %; finalize steps {100*sum(st[k][p] for k in fin)/d[p]['chain_sum']:.0f} %")
    L.append("")
L += ["## fetch-overlap flags (midrun_fetch.log: FETCH 23:57:40Z - 23:58:12Z; A1 started 23:58:04Z)",
      "- process 1: nvidia-smi log 23:58:05.0 - 23:59:00.6Z; the first ~7 s (23:58:05 - 23:58:12) overlap the fetch: ALL p1 rows are flagged **fetch-overlap** (replay start time inside the process is not logged; raw stamp files were written at 23:58:59.97Z). A p1-vs-p2 agreement (rule 1) is the check; p1 rows are not discarded.",
      "- process 2: 23:59:00.9 - 23:59:04.2Z: no overlap.", ""]
(ROOT / "dev/research/windowB_results_2026-10-31/a1_readout.md").write_text("\n".join(L))
print("\n".join(L))
