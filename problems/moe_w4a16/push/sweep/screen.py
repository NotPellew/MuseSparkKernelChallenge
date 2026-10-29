#!/usr/bin/env python3
"""Screen sweep variants against hard5 on bs8, bs16, and bs32.

One process. Each variant is prepared once (unchanged modules hit the v216h5
cache). Per shape: reference.check_implementation on both sides, then 8 paired
CUDA-graph reps with a 256 MB cold-L2 flush, empty-graph overhead subtracted.
Writes results/screen.json. This is a ranking screen, not an abstat verdict.
"""
import importlib.util
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE = ROOT / "problems" / "moe_w4a16" / "rebase" / "cand_vj_hard5.py"
SHAPES = (8, 16, 32)
REPS = 8


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def which(mod, state, bs):
    sfx = state.get("sfx", ())
    if mod.TINY_DEFINES and bs <= mod.TINY_MAX_M:
        return "tiny"
    if mod.TINY2_DEFINES and bs <= mod.TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(mod.TINY2_DEFINES)):
        return "tiny2"
    if mod.MID_DEFINES and bs <= mod.MID_MAX_M:
        return "mid"
    if sfx and "-DOKC_WGS=1" in tuple(mod._main_defines(sfx)):
        return "wgs"
    return "fallback"


def capture(fn):
    import torch

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, out


def timer(flush, sink):
    import torch

    empty = torch.cuda.CUDAGraph()
    tmp = torch.zeros(1, device="cuda")
    with torch.cuda.graph(empty):
        tmp.add_(1)

    def timed(graph):
        torch.sum(flush, dim=0, out=sink)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        return start, end

    samples = []
    for _ in range(30):
        start, end = timed(empty)
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1e3)
    overhead = statistics.median(samples)
    print(f"SCREEN_OVERHEAD {overhead:.2f}us", flush=True)
    return timed, overhead


def paired(timed, graph_a, graph_b, b_first, overhead):
    import torch

    first = "B" if b_first else "A"
    other = "A" if first == "B" else "B"
    graphs = {"A": graph_a, "B": graph_b}
    times_a, times_b = [], []
    for rep in range(REPS):
        seq = (first, other) if rep % 2 == 0 else (other, first)
        ev = {side: timed(graphs[side]) for side in seq}
        torch.cuda.synchronize()
        times_a.append(ev["A"][0].elapsed_time(ev["A"][1]) * 1e3 - overhead)
        times_b.append(ev["B"][0].elapsed_time(ev["B"][1]) * 1e3 - overhead)
    return times_a, times_b


def main():
    import torch

    sys.path.insert(0, str(ROOT / "problems" / "moe_w4a16"))
    import reference

    manifest = json.loads((HERE / "MANIFEST.json").read_text())
    variants = [v for v in manifest["variants"] if v.get("screen")]
    if not variants:
        raise SystemExit("no variants marked screen")
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    base = load(BASE, "sw_hard5")
    print("SCREEN_PREPARE hard5", flush=True)
    state_a = base.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    flush = torch.ones(64 * 1024, 1024, device="cuda")
    sink = torch.empty(1024, device="cuda")
    timed, overhead = timer(flush, sink)
    rows = []
    for spec in variants:
        path = HERE / spec["file"]
        print(f"SCREEN_PREPARE {spec['name']}", flush=True)
        try:
            mod = load(path, "sw_" + spec["name"])
            state_b = mod.prepare({k: v.clone() for k, v in weights.items()})
            torch.cuda.synchronize()
        except Exception as exc:
            print(f"SCREEN_PREPARE_FAIL {spec['name']} {exc}", flush=True)
            rows.append({"variant": spec["name"], "bucket": spec["bucket"], "error": f"prepare: {exc}"})
            continue
        for i, bs in enumerate(SHAPES):
            data = reference.generate_input(bs, "ep8", seed=4242 + bs, dist="normal")
            try:
                graph_a, out_a = capture(lambda data=data: base.kernel_fn(data, state_a))
                ok_a, msg_a = reference.check_implementation(data, out_a, weights)
                graph_b, out_b = capture(lambda data=data: mod.kernel_fn(data, state_b))
                ok_b, msg_b = reference.check_implementation(data, out_b, weights)
            except Exception as exc:
                print(f"SCREEN_FAIL {spec['name']} bs{bs} {exc}", flush=True)
                rows.append({"variant": spec["name"], "bucket": spec["bucket"], "bs": bs, "error": str(exc)})
                continue
            times_a, times_b = paired(timed, graph_a, graph_b, b_first=(i % 2 == 1), overhead=overhead)
            med_a = statistics.median(times_a)
            med_b = statistics.median(times_b)
            ratio = statistics.median(b / a for a, b in zip(times_a, times_b))
            row = {
                "variant": spec["name"],
                "knob": spec["knob"],
                "target": spec["bucket"],
                "build": spec["build"],
                "bs": bs,
                "route_a": which(base, state_a, bs),
                "route_b": which(mod, state_b, bs),
                "check_a": bool(ok_a),
                "check_b": bool(ok_b),
                "check_msg_b": str(msg_b).split("\n", 1)[0][:180],
                "median_a_us": med_a,
                "median_b_us": med_b,
                "ratio": ratio,
                "A": times_a,
                "B": times_b,
            }
            rows.append(row)
            print(
                f"SCREEN_ROW {spec['name']} bs{bs} route {row['route_a']}/{row['route_b']} "
                f"check {int(ok_a)}/{int(ok_b)} A {med_a:.2f} B {med_b:.2f} B/A {ratio:.4f}",
                flush=True,
            )
            del graph_a, graph_b, out_a, out_b
            torch.cuda.empty_cache()
        del state_b, mod
        torch.cuda.empty_cache()
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    dest = out_dir / "screen.json"
    dest.write_text(json.dumps({"reps": REPS, "shapes": list(SHAPES), "rows": rows}, indent=2) + "\n")
    print(f"SCREEN_WROTE {dest}", flush=True)
    print(rank_text(rows), flush=True)
    bad = [r for r in rows if r.get("error") or r.get("check_b") is False or r.get("check_a") is False]
    if bad:
        raise SystemExit(f"SCREEN_CHECK_FAIL {len(bad)}")


def rank_text(rows):
    lines = ["bucket variant knob B/A on target  off-target"]
    by_target = {}
    for r in rows:
        if "ratio" not in r or not r.get("check_b"):
            continue
        by_target.setdefault(r["target"], []).append(r)
    for bucket in ("bs8", "bs16", "bs32"):
        group = [r for r in by_target.get(bucket, []) if r["bs"] == int(bucket[2:])]
        group.sort(key=lambda r: r["ratio"])
        for r in group:
            offs = [
                f"bs{o['bs']} {o['ratio']:.4f}"
                for o in rows
                if o.get("variant") == r["variant"] and o.get("bs") != r["bs"] and "ratio" in o
            ]
            lines.append(
                f"{bucket} {r['variant']} {r['knob']} {r['ratio']:.4f}  " + " ".join(offs)
            )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
