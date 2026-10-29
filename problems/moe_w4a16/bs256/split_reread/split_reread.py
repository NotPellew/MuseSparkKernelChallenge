#!/usr/bin/env python3
"""Split-expert re-read probe (H200, measurement only; MoE frozen at c1b 832a2eae).
bs256 routings picked ON THIS GPU (torch's CUDA RNG depends on the SM count): groups with 0 / 1 / 3 extra 64-token jobs
(an expert with > 64 tokens is split into ceil(n/64) WGS jobs, each re-streaming its 27.6 MB of weights), matched on
the distinct-expert count, so only the splits differ in bytes. Times c1b's kernel_fn per seed: cold-L2 CUDA-graph replays,
seeds interleaved, ROUNDS rounds. Writes h200/results/split_reread/split_reread.json and prints a table + the slope.
Caveat: a split needs a hot expert, so the 3-extra group also has 64-token (8 n-tile) jobs: more MMA work per stage. The
ncu DRAM bytes (split_reread_ncu.py) separate re-reads from compute; the cost-table column estimates the compute part.
  python3 problems/moe_w4a16/bs256/split_reread/split_reread.py (repo root)"""
import importlib.util
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "problems", "moe_w4a16"))
import reference  # noqa: E402

C1B = os.path.join(ROOT, "problems", "moe_w4a16", "unitready", "cand_push_c1b.py")
OUT = os.path.join(ROOT, "h200", "results", "split_reread")
ROUNDS = int(os.environ.get("SR_ROUNDS", "40"))
CA = [112, 135, 140, 158, 173, 185, 200, 207]
CB = [100, 104, 115, 123, 132, 144, 156, 174]
BS = 256


def stats(seed):
    d = reference.generate_input(BS, "ep8", seed=seed, dist="normal", device="cuda")
    ids = d["topk_ids"]
    c = torch.bincount(ids[(ids >= 0) & (ids < 32)].long(), minlength=32).tolist()
    jobs = []
    for n in c:
        while n > 0:
            jobs.append(min(64, n))
            n -= 64
    nt = [(j + 7) // 8 for j in jobs]
    cost = sum(CA[k - 1] * 512 + CB[k - 1] * 256 for k in nt)
    return {"seed": seed, "experts": sum(1 for n in c if n), "extra": len(jobs) - sum(1 for n in c if n),
            "max_count": max(c), "jobs": len(jobs), "ntile_hist": [nt.count(k) for k in range(1, 9)], "cost_model": cost}


def pick(per_group=3, base=910000, scan=4000):
    cand = {0: [], 1: [], 3: []}
    for sd in range(base, base + scan):
        s = stats(sd)
        if s["extra"] in cand:
            cand[s["extra"]].append(s)
    # the distinct-expert count with the most seeds available in every group, nearest the 0-group median
    best, bestn = None, -1
    for e in sorted({s["experts"] for g in cand.values() for s in g}):
        n = min(sum(1 for s in cand[g] if s["experts"] == e) for g in cand)
        if n > bestn:
            best, bestn = e, n
    out = []
    for g in (0, 1, 3):
        same = [s for s in cand[g] if s["experts"] == best]
        rest = sorted((s for s in cand[g] if s["experts"] != best), key=lambda s: abs(s["experts"] - best))
        out.extend((same + rest)[:per_group])
    print(f"SR_PICK target experts {best} (min per group at that count: {bestn}); candidates per group "
          f"{ {g: len(v) for g, v in cand.items()} }", flush=True)
    return out


def load():
    spec = importlib.util.spec_from_file_location("moe_c1b_sr", C1B)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    os.makedirs(OUT, exist_ok=True)
    picks = pick()
    for s in picks:
        print("SR_SEED " + json.dumps(s), flush=True)
    mod = load()
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    graphs, keep = {}, []
    for s in picks:
        data = reference.generate_input(BS, "ep8", seed=s["seed"], dist="normal", device="cuda")
        keep.append(data)

        def fn(data=data):
            return mod.kernel_fn(data, state)

        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(2):
                out = fn()
        torch.cuda.current_stream().wait_stream(st)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, out, weights)
        s["ok"] = bool(ok)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = fn()
        keep.append(out)
        graphs[s["seed"]] = g
    empty = torch.cuda.CUDAGraph()
    tmp = torch.zeros(1, device="cuda")
    with torch.cuda.graph(empty):
        tmp.add_(1)
    times = {s["seed"]: [] for s in picks}
    ovh = []
    order = [s["seed"] for s in picks]
    for r in range(ROUNDS):
        rot = order[r % len(order):] + order[:r % len(order)]
        for sd in rot + ["empty"]:
            flush.add_(1)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            (empty if sd == "empty" else graphs[sd]).replay()
            e1.record()
            torch.cuda.synchronize()
            (ovh if sd == "empty" else times[sd]).append(e0.elapsed_time(e1) * 1000.0)
    o = statistics.median(ovh)
    for s in picks:
        v = sorted(t - o for t in times[s["seed"]])
        s["t_med"] = round(statistics.median(v), 2)
        q = statistics.quantiles(v, n=4)
        s["t_iqr"] = round(q[2] - q[0], 2)
        s["bytes_mb"] = round(s["experts"] * 27.648 + s["extra"] * 27.648, 1)
    # slope: t - (distinct-expert stream term) vs extra, least squares; and the cost-model compute term for comparison
    xs = [s["extra"] for s in picks]
    ys = [s["t_med"] - s["experts"] * 27.648 / 4.05 for s in picks]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else float("nan")
    res = [y - (my + slope * (x - mx)) for x, y in zip(xs, ys)]
    se = (sum(r * r for r in res) / max(1, len(xs) - 2) / sxx) ** 0.5 if sxx else float("nan")
    groups = {}
    for s in picks:
        groups.setdefault(s["extra"], []).append(s)
    print(f"\nSR overhead (empty graph) {o:.2f} us; rounds {ROUNDS}", flush=True)
    print("| seed | experts | extra jobs | max count | jobs | n-tile hist | cost model | t med us | IQR | ok |", flush=True)
    print("|---|---|---|---|---|---|---|---|---|---|", flush=True)
    for s in picks:
        print(f"| {s['seed']} | {s['experts']} | {s['extra']} | {s['max_count']} | {s['jobs']} | {s['ntile_hist']} | {s['cost_model']} | "
              f"{s['t_med']} | {s['t_iqr']} | {s['ok']} |", flush=True)
    for g, ss in sorted(groups.items()):
        print(f"SR_GROUP extra {g}: t med {statistics.median(s['t_med'] for s in ss):.2f} us, experts "
              f"{[s['experts'] for s in ss]}, cost model mean {statistics.mean(s['cost_model'] for s in ss):.0f}", flush=True)
    print(f"SR_SLOPE us per extra read (t minus experts x 27.6 MB / 4.05 TB/s, least squares over {len(xs)} seeds): "
          f"{slope:.2f} +- {se:.2f} (SE)", flush=True)
    json.dump({"rounds": ROUNDS, "overhead_us": o, "seeds": picks, "slope_us_per_read": slope, "slope_se": se},
              open(os.path.join(OUT, "split_reread.json"), "w"), indent=1)
    print("SR_DONE", flush=True)


if __name__ == "__main__":
    main()
