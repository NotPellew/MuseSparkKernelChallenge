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
spec = importlib.util.spec_from_file_location("moe_constant_phase_detail", os.path.join(HERE, "cand_const_phase.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
for name in ("MAIN_DEFINES", "TINY_DEFINES", "TINY2_DEFINES", "MID_DEFINES"):
    setattr(mod, name, tuple(getattr(mod, name)) + ("-DOKC_DEBUG=1",))

weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
state = mod.prepare({k: v.clone() for k, v in weights.items()})
torch.cuda.synchronize()
G = state["grid"]
flush = torch.ones(64 * 1024, 1024, device="cuda", dtype=torch.int32)


def ext_for(bs):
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
    values = sorted(values)
    if not values:
        return None
    n = len(values)
    return {
        "min": values[0],
        "p10": values[min(n - 1, int(0.1 * n))],
        "median": statistics.median(values),
        "p90": values[min(n - 1, int(0.9 * n))],
        "max": values[-1],
    }


base_names = ["entry", "routed", "A_done", "B_done", "barrier", "final", "producer_join", "gather"]
extra_names = [
    "after_gdc", "preissue_setup", "preissued", "unused3", "unused4", "route_eid", "route_plan",
    "route_early", "route_positions", "first_wait", "weight_ready", "x_or_compute", "first_complete",
    "prebarrier", "reset_done", "unused15",
]
result = {"base_md5": "b5569bc70a0da5ef1d3fef82457d7996", "reps": 5, "shapes": {}}
for bs in (1, 8, 16, 32, 128, 256):
    data = reference.generate_input(bs, "ep8", seed=4242 + bs, dist="normal", device="cuda")
    ext = ext_for(bs)
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
    dbg = torch.zeros(G * 40, dtype=torch.int64, device="cuda")
    scratch = list(state["scratch"]) + [dbg]

    def fn():
        ext.okc_run(state["w"], scratch, x, ids, tw, out, 0, 32, G)

    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    reps = []
    event_us = []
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
        main = dbg[:G * 8].view(G, 8).cpu().double()
        extra = dbg[G * 8:G * 24].view(G, 16).cpu().double()
        starts = main[:, 0]
        t00 = starts[starts > 0].min().item()
        relative = {"main": {}, "extra": {}, "durations_us": {}}
        for k, name in enumerate(base_names):
            col = (main[:, k] - t00) / 1000.0
            vals = col[main[:, k] > 0].tolist()
            relative["main"][name] = stats(vals)
        for k, name in enumerate(extra_names):
            if name.startswith("unused"):
                continue
            col = (extra[:, k] - t00) / 1000.0
            vals = col[extra[:, k] > 0].tolist()
            relative["extra"][name] = stats(vals)

        def duration(name, a, b, a_extra=False, b_extra=False):
            aa = extra[:, a] if a_extra else main[:, a]
            bb = extra[:, b] if b_extra else main[:, b]
            valid = (aa > 0) & (bb > 0)
            relative["durations_us"][name] = stats(((bb[valid] - aa[valid]) / 1000.0).tolist())

        duration("route", 0, 1)
        duration("phase_A_after_route", 1, 2)
        duration("phase_B", 2, 3)
        duration("prebarrier_join", 3, 13, b_extra=True)
        duration("grid_barrier", 13, 4, a_extra=True)
        duration("counter_reset", 4, 14, b_extra=True)
        duration("final_pass", 14, 5, a_extra=True)
        duration("first_weight_wait", 9, 10, a_extra=True, b_extra=True)
        duration("weight_to_x_or_compute", 10, 11, a_extra=True, b_extra=True)
        duration("first_complete_after_weight", 10, 12, a_extra=True, b_extra=True)
        duration("preissue_setup", 0, 1, b_extra=True)
        duration("preissue_call", 1, 2, a_extra=True, b_extra=True)
        duration("route_eid", 0, 5, b_extra=True)
        duration("route_plan", 5, 6, a_extra=True, b_extra=True)
        duration("route_early", 6, 7, a_extra=True, b_extra=True)
        duration("route_positions", 7, 8, a_extra=True, b_extra=True)
        reps.append(relative)
    ok, msg = reference.check_implementation(data, out, weights)
    if not ok:
        raise SystemExit(f"phase detail bs{bs} reference failed: {msg}")
    summary = {"event_us": stats(event_us), "reference": str(msg).split("\n")[0], "timeline": {}, "durations_us": {}}
    for section, key in (("main", "timeline"), ("extra", "timeline")):
        for name in reps[0][section]:
            per_stat = {}
            for stat_name in ("min", "median", "p90", "max"):
                vals = [r[section][name][stat_name] for r in reps if r[section][name] is not None]
                per_stat[stat_name] = statistics.median(vals) if vals else None
            summary[key][name] = per_stat
    for name in reps[0]["durations_us"]:
        per_stat = {}
        for stat_name in ("min", "p10", "median", "p90", "max"):
            vals = [r["durations_us"][name][stat_name] for r in reps if r["durations_us"][name] is not None]
            per_stat[stat_name] = statistics.median(vals) if vals else None
        summary["durations_us"][name] = per_stat
    result["shapes"][f"bs{bs}"] = {"summary": summary, "reps": reps}
    print(f"PHASE_DETAIL bs={bs} event_us={summary['event_us']} ref={summary['reference']}", flush=True)
    for name in ("routed", "A_done", "B_done", "barrier", "final", "preissued", "first_wait", "weight_ready", "first_complete", "prebarrier", "reset_done"):
        section = "main" if name in base_names else "extra"
        print(f"PHASE_STAMP bs={bs} {name} {summary['timeline'][name]}", flush=True)
    for name, value in summary["durations_us"].items():
        print(f"PHASE_DURATION bs={bs} {name} {value}", flush=True)
    del graph
    torch.cuda.empty_cache()

out_path = os.path.join(HERE, "results", "phase_detail.json")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w") as f:
    json.dump(result, f)
print(f"PHASE_DETAIL_DONE {out_path}", flush=True)
