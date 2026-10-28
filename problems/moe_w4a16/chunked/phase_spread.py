#!/usr/bin/env python3
import importlib.util
import json
import os
import statistics
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(ROOT, "problems/moe_w4a16"))
import reference

HERE = os.path.dirname(__file__)


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for attr in ("MAIN_DEFINES", "TINY_DEFINES", "TINY2_DEFINES", "MID_DEFINES"):
        setattr(mod, attr, tuple(getattr(mod, attr)) + ("-DOKC_DEBUG=1",))
    return mod


def ext_for(mod, state, bs):
    sfx = state.get("sfx", ())
    if mod.TINY_DEFINES and bs <= mod.TINY_MAX_M:
        defs = tuple(mod.TINY_DEFINES) + sfx
    elif mod.TINY2_DEFINES and bs <= mod.TINY2_MAX_M:
        defs = tuple(mod.TINY2_DEFINES) + sfx
    elif mod.MID_DEFINES and bs <= mod.MID_MAX_M:
        defs = tuple(mod.MID_DEFINES) + sfx
    else:
        defs = tuple(mod._main_defines(sfx)) + sfx
    return mod._ext(defs)


def stats(values):
    values = sorted(float(v) for v in values)
    if not values:
        return None
    return {
        "min": values[0],
        "median": statistics.median(values),
        "max": values[-1],
        "spread": values[-1] - values[0],
    }


def run_side(mod, state, weights, bs, data, flush):
    G = state["grid"]
    ext = ext_for(mod, state, bs)
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
    dbg = torch.zeros(G * 24, dtype=torch.int64, device="cuda")
    scratch = list(state["scratch"]) + [dbg]

    def fn():
        ext.okc_run(state["w"], scratch, x, ids, tw, out, 0, 32, G)

    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    event_us = []
    reps = []
    for _ in range(5):
        dbg.zero_()
        flush.add_(1)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        event_us.append(start.elapsed_time(end) * 1000.0)
        main = dbg[: G * 8].view(G, 8).cpu().double()
        bstart = dbg[G * 8 : G * 24].view(G, 16).cpu().double()
        starts = main[:, 0]
        t0 = starts[starts > 0].min().item()
        entry = ((main[:, 2] - t0) / 1000.0)[main[:, 2] > 0]
        if (bstart > 0).any():
            rel = (bstart - t0) / 1000.0
            first = []
            for row in range(G):
                vals = rel[row][bstart[row] > 0]
                if vals.numel():
                    first.append(vals.min().item())
            all_starts = rel[bstart > 0].tolist()
        else:
            first = entry.tolist()
            all_starts = first
        reps.append({
            "a_done": stats(((main[:, 2] - t0) / 1000.0)[main[:, 2] > 0].tolist()),
            "b_done": stats(((main[:, 3] - t0) / 1000.0)[main[:, 3] > 0].tolist()),
            "cta_first_b": stats(first),
            "all_b_starts": stats(all_starts),
        })
    ok, msg = reference.check_implementation(data, out, weights)
    if not ok:
        raise SystemExit(f"phase spread bs{bs} reference failed: {msg}")
    result = {"event_us": stats(event_us), "reps": reps}
    for key in ("a_done", "b_done", "cta_first_b", "all_b_starts"):
        result[key] = {
            stat: statistics.median(r[key][stat] for r in reps if r[key] is not None)
            for stat in ("min", "median", "max", "spread")
        }
    del graph
    return result


def main():
    mods = {
        "base": load("moe_chunked_base_phase", "cand_chunked_base_phase.py"),
        "chunked": load("moe_chunked_phase", "cand_chunked_phase.py"),
    }
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    states = {name: mod.prepare({k: v.clone() for k, v in weights.items()}) for name, mod in mods.items()}
    torch.cuda.synchronize()
    flush = torch.ones(64 * 1024, 1024, dtype=torch.int32, device="cuda")
    result = {"reps": 5, "shapes": {}}
    for bs in (1, 8, 16, 32, 128, 256):
        data = reference.generate_input(bs, "ep8", seed=4242 + bs, dist="normal", device="cuda")
        row = {}
        for name, mod in mods.items():
            row[name] = run_side(mod, states[name], weights, bs, data, flush)
            print(f"PHASE_SPREAD bs={bs} side={name} " + json.dumps(row[name]), flush=True)
        result["shapes"][f"bs{bs}"] = row
        torch.cuda.empty_cache()
    path = os.path.join(HERE, "results", "phase_spread.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f)
    print(f"PHASE_SPREAD_DONE {path}", flush=True)


if __name__ == "__main__":
    main()
