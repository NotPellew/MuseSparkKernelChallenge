"""Recompute local times and conditional serving sensitivities from retained receipts."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

packet = Path(__file__).resolve().parents[1]
ev = packet / "evidence"
original = json.loads(next((packet.parent / "B").glob("scored_run*.json")).read_bytes())["result"]
mq = json.loads((ev / "mq-final/summary.json").read_text())["rows"]
prep = json.loads((ev / "draft-prepare.json").read_text())["rows"]
probs = json.loads((ev / "sample-probs.json").read_text())["rows"]


def write(name, rows):
    with (ev / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        for row in rows:
            w.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def median_us(cells, side, index, **where):
    return median(pair[index] for row in cells if row["arm"] == side
                  and all(row[key] == value for key, value in where.items()) for pair in row["us"])


local, sensitivity = [], []
for r in mq:
    m = r["all_rank_max_median_us"]
    cpu = r["summed_rank_process_cpu_per_poll_us"]
    local.append(dict(ranks=r["world_size"], arrivals=r["skew"], payload=r["payload"],
                      parent_us=m["A"]["max_wall_ns"], aa_us=m["C"]["max_wall_ns"],
                      candidate_us=m["D"]["max_wall_ns"], parent_poll_us=m["A"]["max_poll_ns"],
                      candidate_poll_us=m["D"]["max_poll_ns"], parent_min_us=m["A"]["max_heartbeat_ns"],
                      candidate_min_us=m["D"]["max_heartbeat_ns"], parent_cpu_us=cpu["A"],
                      candidate_cpu_us=cpu["D"], paired_speed=r["A_over_D_median"],
                      ci95_low=r["A_over_D_95pct"][0], ci95_high=r["A_over_D_95pct"][1]))
write("poll-times.csv", local)
cells = []
for bs in (1, 4, 16, 32):
    for name, records, tests in [
        ("prepare/grow", prep, dict(stream=False, size=bs, needed=True)),
        ("prepare/reserved", prep, dict(stream=False, size=bs, needed=False)),
        ("probabilities/uniform", probs, dict(bs=bs, uniform=True)),
        ("probabilities/mixed", probs, dict(bs=bs, uniform=False)),
    ]:
        for i, metric in enumerate(("enqueue", "wall")):
            times = [median_us(records, a, i, **tests) for a in "ACD"]
            cells.append(dict(users=bs, operation=name, metric=metric, parent_us=times[0],
                              aa_us=times[1], candidate_us=times[2], delta_us=times[0]-times[2]))
write("dflash-times.csv", cells)


def at(curve, target):
    points = sorted(curve)
    if target <= points[0][0]:
        return points[0][1]
    for (x0,y0), (x1,y1) in zip(points, points[1:]):
        if target <= x1:
            return y0 * (y1 / y0) ** (math.log(target/x0) / math.log(x1/x0))
    return points[-1][1]


shape = original["shape"]
curve = [(r["tok_s_per_user_e2e"], r["tok_s_per_gpu"]) for r in original["rungs"]]
for shares in (0, .25, 1):
    rates, current = [], []
    for rung in original["rungs"]:
        bs = rung["concurrency"]
        # Representative staggered arrivals. 1.0 assumes every measured saving
        # is additive/exposed. Fractions of local savings are sensitivities.
        poll = next(r for r in local if r["ranks"]==8 and r["arrivals"]=="staggered" and r["payload"]=="empty")
        poll_us = poll["parent_us"]-poll["candidate_us"]
        def delta(op):
            return next(c["delta_us"] for c in cells if c["operation"]==op and c["users"]==bs and c["metric"]=="wall")
        prepare_us = delta("prepare/grow")
        sample_us = delta("probabilities/uniform")
        steps = shape["turns"] * (shape["output_mean"]-1) / rung["acceptance"]
        wall = shape["turns"]*shape["output_mean"]/rung["tok_s_per_user_e2e"]
        saving = shares * (poll_us+prepare_us+sample_us)*steps/1e6
        gain = wall / (wall-saving)
        rates.append(gain)
        current.append(dict(exposure=shares,users=bs,empty_poll_delta_us=poll_us,prepare_delta_us=prepare_us,
                            sampling_delta_us=sample_us,steps=steps,slot_seconds=wall,
                            conversation_saving_s=saving,throughput_gain_pct=100*(gain-1)))
    new_curve = [(x*g, y*g) for (x,y),g in zip(curve,rates,strict=True)]
    for row,point in zip(current,original["frontier"]["points"],strict=True):
        inc = at(new_curve,point["tok_s_per_user"])/at(curve,point["tok_s_per_user"])
        row.update(frontier_increment_pct=100*(inc-1),modeled_ratio=point["ratio"]*inc)
        sensitivity.append(row)
write("sensitivity.csv", sensitivity)
