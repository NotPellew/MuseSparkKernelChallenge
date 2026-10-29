#!/usr/bin/env python3
"""MoE phase table (CPU only, no GPU). Reads measured artifacts, writes
dev/research/moe_phase_table.csv and dev/research/moe_phase_table.json.

Sources (all MEASURED on H200 earlier; this script only does arithmetic = MODELED columns):
  stamps : problems/decode_layer/rebase/lab/results/fusion/moe_phases.json   (job 0252, DBG build, median of 12 cold replays)
  routing: problems/decode_layer/rebase/lab/results/fusion/route_stats.json  (job 0245, exact local experts per shape)
  nsys/ncu: problems/decode_layer/rebase/lab/results/fusion/roofline_np2b.json (job 0235, uninstrumented duration + DRAM bytes)
  standalone board times: dev/research/GROKBOT_answer_2026-10-29n_moe_study_search.md §1 (judge numbers, c1b era)
"""
import json, csv, math, os
R = os.path.dirname(os.path.abspath(__file__)) + "/../../.."
F = R + "/problems/decode_layer/rebase/lab/results/fusion/"
W13 = 8192 * 4096 * 0.5 + 8192 * 4096 / 16   # 4-bit codes + 1 FP8 scale per 16 = 18,874,368 B
W2 = 4096 * 4096 * 0.5 + 4096 * 4096 / 16     # 9,437,184 B
BW_IDEAL = 4.45   # TB/s, best DRAM stream measured (520 MB+, some nodes)
LEADER = 2.3226 / 2.6888  # leader time / our time if the gap were uniform across shapes

st = json.load(open(F + "moe_phases.json"))
rs = {s["i"]: s for s in json.load(open(F + "route_stats.json"))["shapes"]}
rf = json.load(open(F + "roofline_np2b.json"))
nsys = []
for sh in rf:
    for k in sh["pos"]:
        if k["stage"] == "moe":
            nsys.append((k["dur"], k["dram"]))
names = ["d1s", "d1f", "d16s", "d16f", "d32s", "d32f", "v8s", "v8f", "v128s", "v128f", "v256s", "v256f"]
# split-expert re-reads (T3 probe, box 0572, MEASURED: 7.41 us per extra read, ~25 MB, ~90% to HBM)
REREAD_US = 7.41
spl = json.load(open(R + "/dev/research/split_reread_counts.json"))  # from split_reread_counts.py (CPU)
def reread_us(name, extra, dram_excess):
    if name.startswith("d16"):  # MID skinny split: use the ncu DRAM excess over T<=8 non-weight traffic (~2.4 MB) at the W2/W13 rate
        return max(0.0, dram_excess - 2.4) / 3.13
    return extra * REREAD_US
rows = []
for i, r in enumerate(st):
    s = r["stamps"]; T = r["T"]; n = rs[i]["moe_local_experts"]
    assert rs[i]["T"] == T
    med = lambda k: s[k]["med"]
    start = med("WGS ranges") if "WGS ranges" in s else med("routing tables")
    ph = {
        "wait": med("after wait"),
        "route": med("routing tables") - med("after wait"),
        "gather": (med("WGS ranges") - med("routing tables")) if "WGS ranges" in s else 0.0,
        "w13": med("phase A done") - start,
        "w2": med("phase B done") - med("phase A done"),
        "tail": med("grid barrier") - med("phase B done"),
        "combine": s["exit"]["max"] - med("grid barrier"),
    }
    total = s["exit"]["max"]
    mbA, mbB = n * W13 / 1e6, n * W2 / 1e6
    idA, idB = mbA / BW_IDEAL, mbB / BW_IDEAL
    ideal = idA + idB
    dur0235, dram = nsys[i]
    row = dict(shape=names[i], T=T, local_experts=n, local_pairs=rs[i]["moe_local_pairs"],
               mb_w13=round(mbA, 1), mb_w2=round(mbB, 1), mb_needed=round(mbA + mbB, 1),
               mb_dram_ncu=round(dram / 1e6, 1),
               **{f"us_{k}": round(v, 2) for k, v in ph.items()},
               us_total_stamped=round(total, 2), us_kernel_nsys=round(dur0235, 2),
               tbs_w13=round(mbA / ph["w13"], 2), tbs_w2=round(mbB / ph["w2"], 2),
               tbs_whole=round((mbA + mbB) / total, 2),
               us_A_spread=round(s["phase A done"]["max"] - med("phase A done"), 2),
               us_B_spread=round(s["phase B done"]["max"] - med("phase B done"), 2),
               us_ideal_445=round(ideal, 2),
               loss_wait_route=round(ph["wait"] + ph["route"], 2), loss_gather=round(ph["gather"], 2),
               loss_w13=round(ph["w13"] - idA, 2), loss_w2=round(ph["w2"] - idB, 2),
               loss_tail=round(ph["tail"], 2), loss_combine=round(ph["combine"], 2),
               loss_total=round(total - ideal, 2),
               us_leader_implied=round(total * LEADER, 2), us_gap_to_leader=round(total * (1 - LEADER), 2))
    ex = spl["decode"][names[i]]["extra"]
    rr = reread_us(names[i], ex, row["mb_dram_ncu"] - row["mb_needed"])
    row["extra_reads"] = ex; row["us_reread"] = round(rr, 2)
    row["loss_w13"] = round(row["loss_w13"] - rr * 2 / 3, 2); row["loss_w2"] = round(row["loss_w2"] - rr / 3, 2)
    row["loss_reread"] = round(rr, 2)
    rows.append(row)
out = R + "/dev/research/moe_phase_table.csv"
with open(out, "w", newline="") as f:
    f.write("# MEASURED: local_experts, local_pairs (0245); us_wait..us_combine, us_total_stamped, spreads (0252 stamps, DBG build, median of 12); "
            "us_kernel_nsys, mb_dram_ncu (0235 uninstrumented). MODELED (arithmetic): mb_w13/w2/needed, tbs_*, us_ideal_445, loss_*, us_leader_implied, us_gap_to_leader, extra_reads (exact routing x kernel split rule, CPU), us_reread + loss_reread (T3 box 0572 slope 7.41 us/read; d16 from ncu DRAM excess). us_reread sits INSIDE us_w13/us_w2; loss_w13/loss_w2 exclude it so the loss_* columns still sum to loss_total\n")
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# standalone board shapes (judge) for the score calculator
board = [  # shape, bs, ours_us, sglang_us, touched_MB (judge mean)  -- MEASURED (29n §1)
    ("decode 1", 1, 25.6, 78.5, 72.5), ("decode 16", 16, 99.8, 195.6, 341.1), ("decode 32", 32, 125.5, 203.9, 457.8),
    ("verify 1", 8, 68.4, 150.4, 241.8), ("verify 16", 128, 182.6, 467.7, 639.2), ("verify 32", 256, 222.5, 629.7, 701.8)]
calc = []
for name, bs, ours, sg, mb in board:
    pr = [r for r in rows if r["T"] == bs]
    avg = lambda k: sum(r[k] for r in pr) / len(pr)
    mbA, mbB = mb * 2 / 3, mb / 3
    rA = sum(r["mb_w13"] for r in pr) / sum(r["us_w13"] for r in pr)
    rB = sum(r["mb_w2"] for r in pr) / sum(r["us_w2"] for r in pr)
    pre = avg("us_wait") + avg("us_route") + avg("us_gather")
    tail, comb = avg("us_tail"), avg("us_combine")
    model = pre + mbA / rA + mbB / rB + tail + comb
    calc.append(dict(name=name, bs=bs, ours=ours, sglang=sg, mb=mb, mbA=round(mbA, 2), mbB=round(mbB, 2),
                     rA=round(rA, 3), rB=round(rB, 3), pre=round(pre, 2), tail=round(tail, 2), comb=round(comb, 2),
                     model=round(model, 2), resid=round(ours - model, 2)))
gm = math.exp(sum(math.log(c["sglang"] / c["ours"]) for c in calc) / 6)
json.dump(dict(rows=rows, calc=calc, geomean_base=gm), open(R + "/dev/research/moe_phase_table.json", "w"), indent=1)
for r in rows:
    print(r["shape"], r["local_experts"], r["us_total_stamped"], r["us_kernel_nsys"], "A", r["us_w13"], r["tbs_w13"], "B", r["us_w2"], r["tbs_w2"],
          "loss", r["loss_wait_route"], r["loss_gather"], r["loss_w13"], r["loss_w2"], r["loss_tail"], r["loss_combine"], "=", r["loss_total"], "lead", r["us_gap_to_leader"])
for c in calc: print(c)
print("geomean", gm)

for c in calc:
    st_ = spl["standalone"][str(c["bs"])]
    per = REREAD_US if c["bs"] >= 32 else 3.3   # MID (bs16): d16s/d16f measured 6.9 / ~0 us per extra read -> ~3.3 average
    c["reread_mean"] = round(st_["mean"] * per, 2); c["reread_median"] = round(st_["median"] * per, 2)
# ---- puzzle answers / score impact on the standalone board (MODELED) ----
def gain(save):  # save: list of µs saved per board shape -> geomean multiplier
    return math.exp(sum(math.log(c["ours"] / (c["ours"] - s)) for c, s in zip(calc, save)) / 6)
def by_T(key):
    return [sum(r[key] for r in rows if r["T"] == c["bs"]) / 2 for c in calc]
summ = {}
for k in ["loss_wait_route", "loss_gather", "loss_w13", "loss_w2", "loss_tail", "loss_combine"]:
    v = by_T(k)
    if k == "loss_w13": v = [c["mbA"] / c["rA"] - c["mbA"] / BW_IDEAL for c in calc]  # judge bytes, measured rate
    if k == "loss_w2": v = [c["mbB"] / c["rB"] - c["mbB"] / BW_IDEAL for c in calc]
    summ[k] = dict(per_shape=[round(x, 2) for x in v], sum=round(sum(v), 2), gain=round(gain(v), 4))
rm = [c["reread_mean"] for c in calc]; rmed = [c["reread_median"] for c in calc]
summ["reread_mean_view"] = dict(per_shape=rm, gain=round(gain(rm), 4))
summ["reread_median_view"] = dict(per_shape=rmed, gain=round(gain(rmed), 4))
for k in ("loss_w13", "loss_w2"):  # take the re-read share out of the stream-rate losses (it sits inside those phase times)
    sh = 2 / 3 if k == "loss_w13" else 1 / 3
    v = [max(0.0, x - r * sh) for x, r in zip(summ[k]["per_shape"], rm)]
    summ[k] = dict(per_shape=[round(x, 2) for x in v], sum=round(sum(v), 2), gain=round(gain(v), 4))
holes = [a + b + c + d for a, b, c, d in zip(by_T("loss_wait_route"), by_T("loss_gather"), by_T("loss_tail"), by_T("loss_combine"))]
summ["holes_all"] = dict(per_shape=[round(x, 2) for x in holes], gain=round(gain(holes), 4))
w13_43 = [max(0.0, c["mbA"] / c["rA"] - c["mbA"] / 4.3) for c in calc]
summ["w13_at_4.3"] = dict(per_shape=[round(x, 2) for x in w13_43], gain=round(gain(w13_43), 4))
allideal = [a + b + h + r for a, b, h, r in zip(summ["loss_w13"]["per_shape"], summ["loss_w2"]["per_shape"], holes, rm)]
summ["all_ideal"] = dict(per_shape=[round(x, 2) for x in allideal], gain=round(gain(allideal), 4))
summ["leader_needed_gain"] = round(2.6888 / 2.3226, 4)
spans = [sh["span"] for sh in rf]
dsave = [r["us_reread"] for r in rows]
summ["reread_decode"] = dict(per_shape=dsave, spans=[round(x, 1) for x in spans],
    gain_all12=round(math.exp(sum(math.log(t / (t - x)) for t, x in zip(spans, dsave)) / 12), 4),
    gain_T256_only=round(math.exp(sum(math.log(t / (t - x)) for t, x, r in zip(spans, dsave, rows) if r["T"] == 256) / 12), 4))
for k, v in summ.items(): print(k, v)
d = json.load(open(R + "/dev/research/moe_phase_table.json")); d["summary"] = summ; d["calc"] = calc
json.dump(d, open(R + "/dev/research/moe_phase_table.json", "w"), indent=1)
