"""Measure the projection cost displaced onto the router stream. Transport is excluded."""
import argparse
import csv
import gc
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from router_gpu import EightRankInputs, execute_branch
from router_local_gpu import REL, read_tensor, router_class, time_graphs


def trace(fn, work, arm, rows):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                             torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    path = work / f"{arm}-{rows}.json"
    prof.export_chrome_trace(str(path))
    ev = json.loads(path.read_text())["traceEvents"]
    ops = sorted((e for e in ev if e.get("cat") in {"gpu_memset", "gpu_memcpy", "kernel"}),
                 key=lambda e: e["ts"])
    apis = {e.get("args", {}).get("correlation"): e for e in ev
            if e.get("cat") in {"cuda_runtime", "cuda_driver"} and "correlation" in e.get("args", {})}
    assert ops and len({op["args"]["stream"] for op in ops}) == 1
    records = []
    for i, op in enumerate(ops):
        api = apis[op["args"]["correlation"]]
        start, dur = op["ts"], op["dur"]
        prev = ops[i-1]["ts"] + ops[i-1]["dur"] if i else start
        next_start = ops[i+1]["ts"] if i+1 < len(ops) else start + dur
        records.append(dict(arm=arm, rows=rows, op=i, category=op["cat"], name=op["name"], stream=op["args"]["stream"],
            activity_bytes=op["args"].get("bytes", ""), api=api["name"], cpu_start_us=api["ts"]-ops[0]["ts"], cpu_duration_us=api["dur"],
            gpu_start_us=start-ops[0]["ts"], gpu_duration_us=dur,
            submit_to_start_us=start-api["ts"], gap_before_us=start-prev,
            gap_after_us=next_start-start-dur,
            gap_source=("first op" if i==0 else "host submission after predecessor" if api["ts"]>prev
                        else "earlier submission; runtime scheduling or GPU dependency unresolved")))
    return records


def measure(args, gate, owned_fn, group, rows):
    width, experts = gate.weight.shape[1], gate.weight.shape[0]
    block = (rows + group.world_size - 1) // group.world_size
    start = group.rank_in_group * block
    x = torch.randn((rows, width), dtype=torch.bfloat16, device="cuda")
    owned = x[start:start+block].contiguous()
    if len(owned) < block:
        owned = torch.nn.functional.pad(owned, (0, 0, 0, block-len(owned)))
    router_buffer = torch.zeros_like(x)
    ref = lambda: gate.forward_split2(x)
    new = lambda: owned_fn(SimpleNamespace(gate=gate), owned, None, router_buffer, True)
    valid = min(block, rows-start)
    mem, outputs = {}, {}
    for arm, fn in (("F", ref), ("G", new)):
        fn()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        outputs[arm] = fn()
        mem[arm] = torch.cuda.max_memory_allocated() - before
    assert torch.equal(outputs["F"][start:start+valid], outputs["G"][:valid])
    del outputs
    measured = time_graphs(ref, new)
    for sample in measured["blocks"]:
        sample["arm"] = {"b_full": "F", "e_local": "G"}[sample["arm"]]
    measured["median_ms"] = dict(zip(("F","G"), (measured["median_ms"][k] for k in ("b_full", "e_local"))))
    measured.update(rows=rows, width=width, experts=experts, rank=group.rank_in_group, eager_peak_extra_bytes=mem,
                    reusable_buffer_bytes=router_buffer.numel()*router_buffer.element_size())
    traced = [op for arm, fn in (("F", ref), ("G", new)) for op in trace(fn, args.work, arm, rows)]
    return measured, traced


def main(args):
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1., (8 << 30)/props.total_memory))
    torch.manual_seed(16846)
    weights = json.loads((args.weights/"slices.json").read_text())["slices"]
    group = EightRankInputs()
    group.rank_in_group = 7
    cls, sh = router_class(args.candidate)
    old, _ = router_class(args.parent)
    # The original and candidate sides use the same actual router class source.
    import ast
    def klass(tree):
        return next(ast.dump(node) for node in ast.parse((tree/REL).read_text()).body
                    if isinstance(node, ast.ClassDef) and node.name == old.__name__)
    assert klass(args.parent) == klass(args.candidate)
    execute_branch(args.candidate, args.candidate/"python/sglang/srt/layers/layernorm_sp.py", group)
    gate = cls(8192, 256, torch.float32)
    weight = read_tensor(args.weights, weights, "model.language_model.layers.30.mlp.gate.weight")
    gate.weight = torch.nn.Parameter(weight, requires_grad=False)
    gate._build_split2()
    data, traces = [], []
    for rows in (4096, 4097, 8192, 8624, 16384):
        cell, events = measure(args, gate, group.owned_fn, group, rows)
        data.append(cell)
        traces.extend(events)
        print(rows, cell["median_ms"], cell["eager_peak_extra_bytes"], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    result = dict(patch_md5=args.md5, source_sha256=sh, device=props.name, rank=group.rank_in_group,
                  cells=data, scope="local projection only; no interconnect, pooling or routing")
    (args.work/"router_cost.json").write_text(json.dumps(result, indent=2)+"\n")
    with (args.work/"router_kernels.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=traces[0], lineterminator="\n")
        w.writeheader()
        w.writerows(traces)
    print("ROUTER_COST_PASS", args.md5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("parent", "candidate", "weights", "work"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--md5", required=True)
    with torch.no_grad():
        main(parser.parse_args())
