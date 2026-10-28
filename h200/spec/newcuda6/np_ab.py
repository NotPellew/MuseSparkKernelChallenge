#!/usr/bin/env python3
"""NEWCUDA_6 paired A/B for the flag sweep: one process = one block (dev/kb/infra.md "A/B protocol: noise vs real").

Same protocol as dev/tools/vj_ab.py: both variants built and prepared in ONE process, CUDA-graph replay, a 256 MB
read as the L2 flush before every replay, cuda events around the replay, the empty-graph cost subtracted, the two
sides alternating first place every rep. A is the frozen candidate; B is the patched copy run with NP_XFLAGS /
NP_XDROP / NP_XTAG in the environment (one variant per block set).

usage (repo root, H200 dev box, exclusive lane):
  python3 h200/spec/newcuda6/np_ab.py block moe|attn|decode A.py B.py out.json AB|BA reps
  python3 h200/spec/newcuda6/np_ab.py run moe --variant 'aa|' --variant 'rul10|-Xptxas --register-usage-level=10' ...
        [--blocks 5] [--reps 24] [--outdir DIR]      # 'name|flags|drop' ; writes DIR/<name>.json + abstat report
"""
from __future__ import annotations

import importlib.util
import json
import os
import statistics
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PATCHED = {
    "moe": "h200/spec/newcuda6/patched/moe6.py",
    "attn": "h200/spec/newcuda6/patched/attn6.py",
    "decode": "h200/spec/newcuda6/patched/dec6.py",
}


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _capture(fn):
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


def _timer():
    import torch

    flush = torch.ones(64 * 1024, 1024, device="cuda")
    sink = torch.empty(1024, device="cuda")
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
    for _ in range(50):
        a, b = timed(empty)
        torch.cuda.synchronize()
        samples.append(a.elapsed_time(b) * 1e3)
    overhead = statistics.median(samples)
    print(f"AB_OVERHEAD {overhead:.2f}us", flush=True)
    return timed, overhead


def _paired(timed, ga, gb, reps, b_first, overhead):
    import torch

    graphs = {"A": ga, "B": gb}
    first = "B" if b_first else "A"
    other = "A" if first == "B" else "B"
    ta, tb = [], []
    for rep in range(reps):
        seq = (first, other) if rep % 2 == 0 else (other, first)
        ev = {s: timed(graphs[s]) for s in seq}
        torch.cuda.synchronize()
        ta.append(ev["A"][0].elapsed_time(ev["A"][1]) * 1e3 - overhead)
        tb.append(ev["B"][0].elapsed_time(ev["B"][1]) * 1e3 - overhead)
    return ta, tb


# --------------------------------------------------------------------------------------- per-problem adapters
def _setup(problem, mods, states, check_block):
    """-> (shapes, make(side, shape) -> (graph, out, data, check_fn))."""
    import torch

    if problem == "moe":
        sys.path.insert(0, os.path.join(ROOT, "problems/moe_w4a16"))
        import reference  # noqa: E402

        weights = reference.generate_weights(reference.WEIGHTS_SEED)
        for side in mods:
            states[side] = mods[side].prepare({k: v.clone() for k, v in weights.items()})
        torch.cuda.synchronize()
        shapes = [(1, "normal"), (8, "normal"), (16, "normal"), (32, "normal"), (128, "normal"), (256, "normal")]

        def make(side, shape):
            bs, dist = shape
            data = reference.generate_input(bs, "ep8", seed=4242 + bs, dist=dist)
            graph, out = _capture(lambda: mods[side].kernel_fn(data, states[side]))
            return graph, out, data, (lambda: reference.check_implementation(data, out, weights))

        return [f"bs{b}" for b, _ in shapes], make, shapes

    if problem == "attn":
        sys.path.insert(0, os.path.join(ROOT, "problems/attention_decode"))
        import harness_ad as H  # noqa: E402
        import reference  # noqa: E402

        shapes = list(H.SCORED)

        def make(side, shape):
            data = reference.generate_input(seed=4242, **H.parse(shape))
            graph, out = _capture(lambda: mods[side].kernel_fn(data))
            return graph, out, data, (lambda: reference.check_implementation(data, reference.collect(data, out)))

        keys = [s.replace(", ctx 80000, heads tp8", "").replace(", page 1", "").replace(", spread agentic", "")
                for s in shapes]
        return keys, make, shapes

    if problem == "decode":
        sys.path.insert(0, os.path.join(ROOT, "problems/decode_layer"))
        import local_check as lc  # noqa: E402
        import reference  # noqa: E402

        weights = reference.generate_weights(reference.WEIGHTS_SEED)
        for side in mods:
            states[side] = mods[side].prepare({k: v.clone() for k, v in weights.items()})
        torch.cuda.synchronize()
        shapes = list(lc.SCORED)

        def make(side, shape):
            i = shapes.index(shape)
            data = lc.make_data(lc.parse_case(shape, 4242 + i), weights)
            graph, out = _capture(lambda: mods[side].kernel_fn(data, states[side]))
            return graph, out, data, (lambda: reference.check_implementation(
                data, reference.collect(data, out), weights))

        keys = [f"b{lc.parse_case(s, 0)['batch']}_{'v' if lc.parse_case(s, 0).get('q_len') else 'd'}_"
                f"{lc.parse_case(s, 0)['layer'][:5]}" for s in shapes]
        return keys, make, shapes

    raise SystemExit(f"unknown problem {problem}")


def block(problem, pa, pb, out_path, order, reps):
    import gc

    import torch

    mods = {}
    for side, path in (("A", pa), ("B", pb)):
        mods[side] = _load(path, f"np6{side}_{problem}")
    states = {}
    keys, make, shapes = _setup(problem, mods, states, check_block=None)
    timed, overhead = _timer()
    do_check = os.environ.get("NP_AB_CHECK", "1") == "1"
    print(f"AB_LOAD {problem} block order={order} reps={reps} A={os.path.basename(pa)} B={os.path.basename(pb)}", flush=True)
    res = {}
    b_first = order[0] == "B"
    for key, shape in zip(keys, shapes):
        sides = ("A", "B")
        gs = {}
        for side in sides:
            g, out, data, chk = make(side, shape)
            if do_check:
                ok, msg = chk()
                print(f"AB_CHECK {side} {key} ok={ok} {str(msg).splitlines()[0][:120]}", flush=True)
                if not ok:
                    raise SystemExit(f"correctness failed on {side} {key}")
            gs[side] = (g, out, data)   # the graph replays into these buffers: keep them alive
        ta, tb = _paired(timed, gs["A"][0], gs["B"][0], reps, b_first, overhead)
        res[key] = {"A": ta, "B": tb}
        print(f"AB_SHAPE {key:<26} n={len(ta)} B/A {statistics.median(b / a for a, b in zip(ta, tb)):.4f}", flush=True)
        del gs
        gc.collect()
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f)
    print("AB_BLOCK_DONE", out_path, flush=True)


def run(argv):
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("problem", choices=("moe", "attn", "decode"))
    ap.add_argument("--a", default="")
    ap.add_argument("--variant", action="append", required=True, help="name|flags|drop")
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--reps", type=int, default=24)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args(argv)
    if a.blocks < 3:
        raise SystemExit("need >= 3 blocks")
    a_path = os.path.join(ROOT, a.a) if a.a else {
        "moe": "problems/moe_w4a16/rebase/cand_vj_hard3.py",
        "attn": "problems/attention_decode/rebase/cand_vj_hard3.py",
        "decode": "problems/decode_layer/rebase/cand_vj_np2b.py",
    }[a.problem]
    b_path = os.path.join(ROOT, os.environ.get("NP_AB_B") or PATCHED[a.problem])
    os.makedirs(a.outdir, exist_ok=True)
    tool = os.path.join(ROOT, "dev/tools/abstat.py")
    aa_blocks = None
    for spec in a.variant:
        parts = spec.split("|")
        name, flags = parts[0], parts[1] if len(parts) > 1 else ""
        drop = parts[2] if len(parts) > 2 else ""
        env = {**os.environ, "NP_XFLAGS": flags, "NP_XDROP": drop, "NP_XTAG": name}
        got = []
        for i in range(a.blocks):
            order = "AB" if i % 2 == 0 else "BA"
            out = os.path.join(a.outdir, f"{name}_block{i}.json")
            print(f"AB_BLOCK_START {name} {a.problem} {i} {order}", flush=True)
            env["NP_AB_CHECK"] = "1" if i == 0 else "0"      # correctness gate once per variant, not every block
            p = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "block", a.problem, a_path, b_path,
                                out, order, str(a.reps)], cwd=ROOT, env=env, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            sys.stdout.write(p.stdout)
            sys.stdout.flush()
            if p.returncode != 0:
                raise SystemExit(f"block {name} {i} failed rc={p.returncode}")
            got.append(json.load(open(out, encoding="utf-8")))
            if name != "aa":   # write after every block: a job killed by its 20 min cap still leaves usable data
                json.dump({"blocks": got, "aa": {"blocks": aa_blocks or []}}, open(
                    os.path.join(a.outdir, f"{name}.json"), "w", encoding="utf-8"))
        if name == "aa":
            aa_blocks = got
            print(f"AB_AA_DONE {a.blocks} blocks", flush=True)
            continue
        doc = {"blocks": got, "aa": {"blocks": aa_blocks}} if aa_blocks else {"blocks": got}
        path = os.path.join(a.outdir, f"{name}.json")
        json.dump(doc, open(path, "w", encoding="utf-8"))
        print(f"AB_WROTE {path}", flush=True)
        subprocess.run([sys.executable, tool, path], cwd=ROOT, check=False)
    print("AB_RUN_DONE", a.outdir, flush=True)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "block":
        _, _, problem, pa, pb, out, order, reps = sys.argv[:8]
        block(problem, pa, pb, out, order, int(reps))
    elif sys.argv[1] == "run":
        run(sys.argv[2:])          # argv[0] is the subcommand name: strip it before argparse
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
