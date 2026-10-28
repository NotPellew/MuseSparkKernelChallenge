"""CUDA-graph replay driver for the work-distribution ncu pass.

WD_MODE=list  (no ncu): record each shape's kernel names with the PyTorch profiler.
WD_MODE=ncu   (under ncu): replay only. The profiler is not used here; ncu owns CUPTI,
and a second subscriber makes it report zero kernels and can fault a later launch.

WD_MODE=list   kernel names via the PyTorch profiler, no ncu.
WD_MODE=ncu    one CUDA-graph replay per shape inside a profiler range.
WD_MODE=eager  one eager kernel_fn per shape inside a profiler range (no graph).
               Used when ncu --graph-profiling node LaunchFailed on this build.

usage: WD_MODE=list|ncu|eager WD_SHAPES=0,1 python3 dev/research/workdist/drive.py <cand.py> <out_prefix>
"""
import json
import os
import sys

import torch

LAYER = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "problems", "decode_layer"))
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


def kernel_names(g):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        g.replay()
        torch.cuda.synchronize()
    evs = sorted([e for e in prof.profiler.kineto_results.events()
                  if e.device_type() == torch.autograd.DeviceType.CUDA], key=lambda e: e.start_ns())
    return [e.name() for e in evs if not e.name().startswith("[CUDA")]


def main():
    cand, prefix = sys.argv[1], sys.argv[2]
    mode = os.environ.get("WD_MODE", "ncu")
    if mode not in ("list", "ncu", "eager"):
        raise SystemExit(f"WD_MODE must be list, ncu, or eager, got {mode}")
    want = os.environ.get("WD_SHAPES", "")
    indices = [int(x) for x in want.split(",") if x.strip()] if want else list(range(len(lc.SCORED)))
    props = torch.cuda.get_device_properties(0)
    print(f"device {props.name} sms={props.multi_processor_count} cc={props.major}.{props.minor} mode={mode}",
          flush=True)
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    mod = lc.load_module(cand)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    flush = torch.ones(64 * 1024, 1024, device="cuda")
    sink = torch.empty(1024, device="cuda")
    shapes = []
    for i in indices:
        text = lc.SCORED[i]
        case = lc.parse_case(text, 4242 + i)
        d = lc.make_data(case, weights)
        g, out = graph_of(mod, state, d)
        for _ in range(2):
            torch.sum(flush, dim=0, out=sink)
            g.replay()
        torch.cuda.synchronize()
        names = kernel_names(g) if mode == "list" else []
        ref = [o.clone() for o in (out if isinstance(out, (tuple, list)) else (out,))]
        shapes.append({"i": i, "text": text, "T": d["config"]["tokens"], "kernels": names,
                       "g": g, "data": d, "out": out, "ref": ref})
        print(f"shape {i}: T={d['config']['tokens']} {len(names) if mode == 'list' else 'replay'} kernels", flush=True)
    if mode == "list":
        meta = [{k: v for k, v in s.items() if k not in ("g", "data", "out", "ref")} for s in shapes]
        json.dump({"cand": cand, "sms": props.multi_processor_count, "shapes": meta},
                  open(prefix + ".order.json", "w"), indent=1)
        if any(not s["kernels"] for s in meta):
            raise SystemExit("list mode recorded a shape with no kernels")
        print("LIST DONE", flush=True)
        return
    for s in shapes:
        torch.sum(flush, dim=0, out=sink)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        if mode == "eager":
            # Whole call, so PDL pairs launch in order. ncu application replay
            # reruns this range; it does not relaunch one graph node alone.
            s["eager_out"] = mod.kernel_fn(s["data"], state)
        else:
            s["g"].replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    bad = 0
    for s in shapes:
        torch.sum(flush, dim=0, out=sink)
        s["g"].replay()
        torch.cuda.synchronize()
        produced = s["eager_out"] if mode == "eager" else s["out"]
        outs = produced if isinstance(produced, (tuple, list)) else (produced,)
        same = all(torch.equal(a, b) for a, b in zip(outs, s["ref"]) if a.dtype in (torch.int32, torch.int64)) and \
            all(float((a.float() - b.float()).abs().max()) <= 1e-2 * float(b.float().abs().max() + 1e-6)
                for a, b in zip(outs, s["ref"]) if a.is_floating_point())
        bad += not same
    print(f"OUTPUT CHECK after timed replays: {'OK' if bad == 0 else f'{bad} shapes differ'}", flush=True)
    print("DRIVER DONE", flush=True)


if __name__ == "__main__":
    main()
