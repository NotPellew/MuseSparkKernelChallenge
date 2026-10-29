#!/usr/bin/env python3
"""bs256 tensor-issue probe (H200, measurement only). Per case (synthetic equal-N routings over 24 experts, N = 8 / 16 /
32 / 64, plus judge-like bs128 / bs256), cold-L2 graph replays of 5 WGS arms (probe_common.ARMS), interleaved, 20 rounds.
Reports per-arm medians, per-stage costs over the phases-skipped arm, and the overlap of dequant (alu) and tensor (mma).
  python3 problems/moe_w4a16/bs256/probe/probe_run.py   (repo root)"""
import json
import os
import statistics
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_common import ARMS, HERE, arm_ext, cases, job_stats, load_probe, reference, run_args  # noqa: E402

ROUNDS = int(os.environ.get("PRB_ROUNDS", "20"))


def main():
    try:
        clk = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
    except Exception as ex:  # noqa: BLE001
        clk = f"n/a ({ex})"
    print(f"PRB_CLOCKS {clk}", flush=True)
    mod = load_probe()
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    G = state["grid"]
    exts = {a: arm_ext(mod, state, a) for a in ARMS}
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    res = {"clocks": clk, "grid": G, "rounds": ROUNDS, "cases": {}}
    for name, data in cases():
        st = job_stats(data, G)
        graphs, keep = {}, []
        for a, ext in exts.items():
            x, ids, tw, out = run_args(mod, state, data)
            keep.append((x, ids, tw, out))  # the captured graph reads these: keep them alive

            def fn(ext=ext, x=x, ids=ids, tw=tw, out=out):
                ext.okc_run(state["w"], state["scratch"], x, ids, tw, out, 0, 32, G)

            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    fn()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            if a == "base":
                ok, msg = reference.check_implementation(data, out, weights)
                st["base_ok"] = bool(ok)
                if not ok:
                    print(f"PRB_BASE_CHECK_FAIL {name}: {msg}", flush=True)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            graphs[a] = g
        times = {a: [] for a in ARMS}
        arms = list(ARMS)
        for r in range(ROUNDS):
            order = arms[r % len(arms):] + arms[:r % len(arms)]
            for a in order:
                flush.add_(1)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                graphs[a].replay()
                e1.record()
                torch.cuda.synchronize()
                times[a].append(e0.elapsed_time(e1) * 1000.0)
        t = {a: statistics.median(v) for a, v in times.items()}
        spc = st["stages_per_cta"]
        per_stage = {a: (t[a] - t["skip"]) / spc for a in ARMS if a != "skip"}
        alu_ex, mma_ex, base_ex = t["alu"] - t["stream"], t["mma"] - t["stream"], t["base"] - t["stream"]
        lo = min(alu_ex, mma_ex)
        overlap = (alu_ex + mma_ex - base_ex) / lo if lo > 0.5 else None
        row = {"stats": st, "t_us": {a: round(v, 2) for a, v in t.items()},
               "t_iqr_us": {a: round(statistics.quantiles(v, n=4)[2] - statistics.quantiles(v, n=4)[0], 2) for a, v in times.items()},
               "per_stage_us": {a: round(v, 4) for a, v in per_stage.items()},
               "excess_over_stream_us": {"alu": round(alu_ex, 2), "mma": round(mma_ex, 2), "base": round(base_ex, 2)},
               "overlap_fraction": None if overlap is None else round(overlap, 3)}
        res["cases"][name] = row
        print(f"PRB_CASE {name}: " + json.dumps(row), flush=True)
        del graphs, keep
        torch.cuda.empty_cache()
    print("\n| case | jobs | npad | skip | stream | alu | mma | base | base−stream | alu−stream | mma−stream | overlap | tensor ideal |", flush=True)
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|", flush=True)
    for name, row in res["cases"].items():
        t, e, s = row["t_us"], row["excess_over_stream_us"], row["stats"]
        print(f"| {name} | {s['jobs']} | {s['npad_mean']:.0f} | {t['skip']} | {t['stream']} | {t['alu']} | {t['mma']} | {t['base']} | "
              f"{e['base']} | {e['alu']} | {e['mma']} | {row['overlap_fraction']} | {s['tensor_us_ideal']:.1f} |", flush=True)
    path = os.path.join(HERE, "results", "probe_run.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(res, open(path, "w"), indent=1)
    print(f"PRB_DONE {path}", flush=True)


if __name__ == "__main__":
    main()
