"""Compare B's full-row router against E's owned-row router in the pinned image.

Exercises the actual Router class from both applied trees and the image's Muse
sigmoid/bias/top-k kernel. Real gate weights and bias, synthetic BF16 hidden
states. The all-gather is modeled by concatenation in rank order. GPU times
cover only one rank's two projections and FP32 addition, without collectives.
"""
import argparse
import ast
import hashlib
import json
import statistics
from pathlib import Path

import torch
from sglang.kernels.ops.moe.muse_spark_routing import fused_muse_spark_routing

REL = Path("python/sglang/srt/models/muse_spark.py")
ROWS = (4096, 4097, 8192, 16384)
RANKS = 8


def router_class(tree):
    path = tree / REL
    source = path.read_text()
    klass = next(n for n in ast.parse(source).body
                 if isinstance(n, ast.ClassDef) and n.name == "MuseSpark1xRouter")
    scope = {"torch": torch, "nn": torch.nn}
    exec(compile(ast.Module(body=[klass], type_ignores=[]), str(path), "exec"), scope)
    return scope[klass.name], hashlib.sha256(source.encode()).hexdigest()


def read_tensor(weights, slices, name):
    item = slices[name]
    data = (weights / item["basename"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == item["sha256"]
    return torch.frombuffer(bytearray(data), dtype=torch.float32).view(item["shape"]).cuda()


def error_ratio(actual, baseline, ref):
    a = (actual.double() - ref).norm().item()
    b = (baseline.double() - ref).norm().item()
    assert b > 0
    return a / b


def changed_set_rows(ids, other):
    return (ids.sort(1).values != other.sort(1).values).any(1).sum().item()


def time_graphs(full_fn, local_fn):
    graphs = {}
    live = []
    for name, fn in (("b_full", full_fn), ("e_local", local_fn)):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = fn()
        graphs[name] = graph
        live.append(output)
    blocks = []
    # ABBA and BAAB reverse order on consecutive blocks. A/A positions retain drift.
    for block in range(4):
        order = ("b_full", "e_local", "e_local", "b_full")
        if block % 2:
            order = tuple("e_local" if name == "b_full" else "b_full" for name in order)
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(8):
                graphs[name].replay()
            end.record()
            end.synchronize()
            blocks.append({"arm": name, "ms": start.elapsed_time(end) / 8})
    return {"blocks": blocks, "median_ms": {
        name: statistics.median(x["ms"] for x in blocks if x["arm"] == name) for name in graphs}}


def profile_graphs(full_fn, local_fn, path):
    # Keep API submission and kernel timestamps together for gap/overlap inspection.
    with torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
    ]) as prof:
        for _ in range(2):
            for name, fn in (("b_full", full_fn), ("e_local", local_fn)):
                with torch.profiler.record_function("router_" + name):
                    fn()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))


def run(args):
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1, (8 << 30) / props.total_memory))
    slices = json.loads((args.weights / "slices.json").read_text())
    base_cls, base_sha = router_class(args.baseline)
    cand_cls, cand_sha = router_class(args.candidate)
    config = json.loads(args.config.read_text())["text_config"]
    multiplier = config["output_multiplier"]
    route_scale = config["routed_scaling_factor"]
    topk = config["num_experts_per_tok"]
    assert (topk, config["hidden_size"], config["num_local_experts"]) == (8, 8192, 256)
    gen = torch.Generator(device="cuda").manual_seed(181139)
    records = []
    defects = []
    for layer in (0, 30, 59, "seeded"):
        if layer == "seeded":
            weight = torch.randn((256, 8192), device="cuda", generator=gen) / (8192 ** 0.5)
            bias = torch.randn((256,), device="cuda", generator=gen) * 0.01
        else:
            prefix = f"model.language_model.layers.{layer}.mlp.gate."
            weight = read_tensor(args.weights, slices["slices"], prefix + "weight")
            bias = read_tensor(args.weights, slices["slices"], prefix + "e_score_correction_bias")
        base = base_cls(8192, 256, torch.float32)
        cand = cand_cls(8192, 256, torch.float32)
        for model in (base, cand):
            model.weight = torch.nn.Parameter(weight, requires_grad=False)
            model.e_score_correction_bias = bias
            model._build_split2()
        wide_weight = weight.double().T
        all_x = torch.randn((max(ROWS), 8192), device="cuda", generator=gen,
                            dtype=torch.float32).to(torch.bfloat16)

        def route(logits):
            return fused_muse_spark_routing(logits, bias, topk, route_scale, multiplier,
                                            router_score_division_eps=1e-15, want_packed=True)

        for rows in ROWS:
            x = all_x[:rows]
            c = (rows + RANKS - 1) // RANKS
            padded = torch.nn.functional.pad(x, (0, 0, 0, c * RANKS - rows)) if rows % RANKS else x
            parts = padded.chunk(RANKS)
            full = base.forward_split2(x)
            # Each rank receives the same concatenated FP32 logits before doing its fused routing.
            gathered = torch.cat([cand.forward_split2(p) for p in parts])[:rows]
            assert x.dtype == torch.bfloat16 and full.dtype == gathered.dtype == torch.float32
            vals, ids, packed = route(full)
            own_vals, own_ids, own_packed = route(gathered)
            ref = torch.cat([p.double() @ wide_weight for p in parts])[:rows]
            _, ideal_ids, _ = route(ref.float())
            ratios = []
            for rank in range(RANKS):
                sl = slice(rank * c, min((rank + 1) * c, rows))
                ratios.append(error_ratio(gathered[sl], full[sl], ref[sl]))
            row = {
                "layer": layer, "rows": rows, "rows_per_rank_padded": c,
                "error_vs_fp64_shard_div_full": ratios,
                "b_vs_e_logit_diff_fraction": (full != gathered).float().mean().item(),
                "b_vs_e_max_logit_abs": (full - gathered).abs().max().item(),
                "b_vs_e_top8_set_changed_rows": changed_set_rows(own_ids, ids),
                "b_vs_e_top8_order_changed_rows": (ids != own_ids).any(1).sum().item(),
                "b_vs_fp64_top8_set_changed_rows": changed_set_rows(ids, ideal_ids),
                "e_vs_fp64_top8_set_changed_rows": changed_set_rows(own_ids, ideal_ids),
                "b_vs_e_packed_diff_rows": (packed != own_packed).any(1).sum().item(),
                "b_vs_e_max_mixture_weight_abs": (vals - own_vals).abs().max().item(),
            }
            assert all(torch.isfinite(v).all().item() for v in (full, gathered, ref, vals, own_vals))
            if layer == 59:
                full_fn = lambda: base.forward_split2(x)
                local_fn = lambda: cand.forward_split2(parts[0])
                row["timing"] = time_graphs(full_fn, local_fn)
                if rows == 16384:
                    profile_graphs(full_fn, local_fn, args.trace)
            if rows == 4096:
                # Dropping the low weight term loses precision. Expert permutation is a rank alignment defect.
                bad = torch.mm(parts[0], cand._split2_hi, out_dtype=torch.float32)
                wrong_order = gathered.roll(shifts=c, dims=0)
                _, wrong_ids, _ = route(wrong_order)
                defects.append({"layer": layer, "drop_low_error_ratio": error_ratio(bad, full[:c], ref[:c]),
                                "rotated_rank_changed_routes": changed_set_rows(wrong_ids, ids)})
            row["pass"] = max(ratios) <= 1.25 and row["b_vs_e_top8_set_changed_rows"] == 0
            records.append(row)
            print(f"L={layer} T={rows} max_error_ratio={max(ratios):.7f} "
                  f"top8_set_changes={row['b_vs_e_top8_set_changed_rows']} pass={row['pass']}", flush=True)
    assert len(records) == 16 and len(defects) == 4
    controls_pass = all(d["rotated_rank_changed_routes"] > 0 for d in defects)
    controls_pass &= next(d for d in defects if d["layer"] == "seeded")["drop_low_error_ratio"] > 1.25
    passed = controls_pass and all(r["pass"] for r in records)
    result = {"device": props.name, "torch": torch.__version__, "source_sha256": {"b": base_sha, "e": cand_sha},
              "input": "independent seeded Gaussian BF16 rows, unit variance; three real router layers plus seeded control",
              "real_weights": slices, "cases": records, "controls": defects, "controls_pass": controls_pass,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "pass": passed}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "weights", "config", "trace", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    with torch.no_grad():
        raise SystemExit(run(parser.parse_args()))
