"""Phase-0 profiling driver (fusion round): one candidate, all 12 scored shapes, CUDA-graph replays as the judge runs
them (cold L2 flush before every replay, flush outside the profiler range in ncu mode).

One prepare; every shape's graph is captured and warmed first, outside any profiler range. Then:
  nsys mode: ONE cudaProfilerStart/Stop range around, per shape, REPS x (flush, replay); the flush kernel (torch.sum
             over a 256 MB buffer) separates replays in the trace, shapes come in order.
  ncu mode:  per shape, flush; cudaProfilerStart; one replay; sync; cudaProfilerStop (ncu --profile-from-start off
             --graph-profiling node profiles every kernel node of that replay).
Writes <out>.order.json: the shape list, per-shape kernel names of one replay (torch.profiler, before any range) and
the replay count, so the parser can segment the trace.

usage: python3 fusion_driver.py <cand.py> <out_prefix> nsys|ncu|list [reps=20]
"""
import json
import os
import sys

import torch
from torch.profiler import ProfilerActivity, profile

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAYER)
import local_check as lc  # noqa: E402
import reference  # noqa: E402


def graph_of(mod, state, data):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod.kernel_fn(data, state)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = mod.kernel_fn(data, state)
    g.replay()
    torch.cuda.synchronize()
    return g, out


def main():
    cand, prefix, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    mod = lc.load_module(cand)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    flush = torch.ones(64 * 1024, 1024, device="cuda")
    sink = torch.empty(1024, device="cuda")
    shapes = []
    for i, text in enumerate(lc.SCORED):
        case = lc.parse_case(text, 4242 + i)
        d = lc.make_data(case, weights)
        g, out = graph_of(mod, state, d)
        okc, _ = reference.check_implementation(d, reference.collect(d, out), weights)
        for _ in range(3):
            torch.sum(flush, dim=0, out=sink)
            g.replay()
        torch.cuda.synchronize()
        ref = [o.clone() for o in (out if isinstance(out, (tuple, list)) else (out,))]
        if int(os.environ.get("NP_ABL_RM", "0")):   # lab/v_abl.py removal mode: time a second graph without the glue kernel(s)
            mod._ABL_ON[0] = False
            g, out = graph_of(mod, state, d)
            mod._ABL_ON[0] = True
            for _ in range(3):
                torch.sum(flush, dim=0, out=sink)
                g.replay()
            torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            g.replay()
            torch.cuda.synchronize()
        evs = sorted([e for e in prof.profiler.kineto_results.events()
                      if e.device_type() == torch.autograd.DeviceType.CUDA], key=lambda e: e.start_ns())
        names = [e.name() for e in evs]
        shapes.append({"i": i, "text": text, "T": d["config"]["tokens"], "B": d["config"]["batch"],
                       "L": d["config"]["q_len"], "weight": case.get("weight") if isinstance(case, dict) else None,
                       "ok": bool(okc), "kernels": names, "g": g, "d": d, "out": out, "ref": ref})
        print(f"shape {i}: T={d['config']['tokens']} ok={okc} {len(names)} kernels", flush=True)
    meta = [{k: v for k, v in s.items() if k not in ("g", "d", "out", "ref")} for s in shapes]
    abl = int(os.environ.get("NP_ABL", "0"))
    if abl:   # lab/v_abl.py: every buffer holds its correct value now; from here on the ablated kernels skip their work
        mod._abl_flag(torch.device("cuda", torch.cuda.current_device())).fill_(1)
        torch.cuda.synchronize()
    json.dump({"cand": cand, "mode": mode, "reps": reps if mode == "nsys" else 1, "shapes": meta},
              open(prefix + ".order.json", "w"), indent=1)
    if mode == "list":
        return
    torch.cuda.synchronize()
    if mode == "nsys":
        torch.cuda.cudart().cudaProfilerStart()
        for s in shapes:
            for _ in range(reps):
                torch.sum(flush, dim=0, out=sink)
                s["g"].replay()
            torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    else:
        for s in shapes:
            torch.sum(flush, dim=0, out=sink)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            s["g"].replay()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
    bad = 0
    for s in shapes:   # the timed replays must leave exactly the outputs of a normal replay (ablation sanity)
        torch.sum(flush, dim=0, out=sink)
        s["g"].replay()
        torch.cuda.synchronize()
        outs = s["out"] if isinstance(s["out"], (tuple, list)) else (s["out"],)
        same = all(torch.equal(a, b) for a, b in zip(outs, s["ref"]) if a.dtype in (torch.int32, torch.int64)) and \
            all(float((a.float() - b.float()).abs().max()) <= 1e-2 * float(b.float().abs().max() + 1e-6)
                for a, b in zip(outs, s["ref"]) if a.is_floating_point())
        bad += not same
    print(f"OUTPUT CHECK after timed replays: {'OK' if bad == 0 else f'{bad} shapes differ'} (NP_ABL={abl})", flush=True)
    print("DRIVER DONE", mode, flush=True)


if __name__ == "__main__":
    main()
