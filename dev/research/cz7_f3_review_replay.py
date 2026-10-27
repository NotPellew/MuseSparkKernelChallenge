import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CANDIDATE = os.path.join(ROOT, "dev/cz7/cand_cz7_f3.py")
RESULTS = os.path.join(ROOT, "dev/research/cz7_f3_replay_results.json")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "dev/r5"))
import reference
import mock_libs

mock_libs.install()
spec = importlib.util.spec_from_file_location("cand_cz7_f3_replay", CANDIDATE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._set_smem_caps()
assert mod._lsk_build() is not None, mod._LSK_ERR

original_occupancy = mod._LSK.lskc_occupancy
occupancy_relaxations = []


def local_cluster_occupancy(var, split, minsmem, cap):
    result = original_occupancy(var, split, minsmem, cap)
    if split > 1 and result >= 0:
        occupancy_relaxations.append((var, split, result))
        return 1_000_000
    return result


mod._LSK.lskc_occupancy = local_cluster_occupancy
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 100
assert reps >= 100
weights = reference.generate_weights(reference.WEIGHTS_SEED)
t0 = time.time()
state = mod.prepare({name: w.clone() for name, w in weights.items()})
prepare_seconds = time.time() - t0
expected = {key: value for key, value in mod.LSKC_TABLE.items()}
missing = [key for key, value in expected.items() if state["table"].get(key) != value]
assert not missing, ("frozen compressed entries not adopted", missing)

results = {
    "candidate": CANDIDATE,
    "sha256": hashlib.sha256(open(CANDIDATE, "rb").read()).hexdigest(),
    "device": torch.cuda.get_device_name(0),
    "prepare_seconds": prepare_seconds,
    "replays_per_shape": reps,
    "cold_l2_bytes": 256 * 2**20,
    "local_only_coresidency_performance_filter_relaxed": True,
    "occupancy_values_before_relaxation": sorted(set(occupancy_relaxations)),
    "frozen_lskc_table": {f"{layer}:{m}": mod._fmt(choice) for (layer, m), choice in expected.items()},
    "shapes": [],
}
flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")
layers = ("qkv_gate", "o", "pooler", "unpooler", "router")
ms = (1, 2, 4, 8, 12, 16, 24, 32, 48)
layer_seed = {layer: i for i, layer in enumerate(layers)}


def selected_choice(layer, m):
    bucket = next(b for b in mod.M_BUCKETS if m <= b)
    choice = state["table"].get((layer, bucket))
    alt = state["prec_alt"].get((layer, bucket))
    if alt is not None and m in alt[0]:
        choice = alt[1]
    return choice


for layer in layers:
    for m in ms:
        initial = reference.generate_input(m, layer, seed=17)
        static = {"x": initial["x"].clone(), "config": initial["config"]}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            mod.kernel_fn(static, state)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = mod.kernel_fn(static, state)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        times = []
        failures = []
        failure_count = 0
        outlier_count = 0
        output_ptr = output.data_ptr()
        for r in range(reps):
            seed = 8_000_000 + layer_seed[layer] * 100_000 + m * 1_000 + r
            dist = "outliers" if r % 3 == 2 else "normal"
            outlier_count += dist == "outliers"
            data = reference.generate_input(m, layer, seed=seed, dist=dist)
            static["x"].copy_(data["x"])
            flush.sum()
            start.record()
            graph.replay()
            end.record()
            torch.cuda.synchronize()
            assert output.data_ptr() == output_ptr
            ok, msg = reference.check_implementation(data, output, weights)
            if not ok:
                failure_count += 1
                if len(failures) < 5:
                    failures.append({"replay": r, "seed": seed, "dist": dist, "message": msg})
            times.append(start.elapsed_time(end) * 1000.0)
        choice = selected_choice(layer, m)
        shape_result = {
            "layer": layer,
            "m": m,
            "choice": mod._fmt(choice),
            "choice_kind": choice[0],
            "replays": reps,
            "passed": reps - failure_count,
            "failures": failures,
            "median_graph_us": statistics.median(times),
            "min_graph_us": min(times),
            "max_graph_us": max(times),
            "p95_graph_us": sorted(times)[int(0.95 * (len(times) - 1))],
            "normal_replays": reps - outlier_count,
            "outlier_replays": outlier_count,
        }
        results["shapes"].append(shape_result)
        print("REPLAY", json.dumps(shape_result), flush=True)
        assert not failures, (layer, m, failures)
        del graph, output, static, start, end

results["nonfinite_prepare_guard"] = {}
bad_weights = dict(weights)
bad_qkv = weights["qkv_gate"].clone()
bad_qkv[0, 0] = float("inf")
bad_qkv[0, 1] = float("nan")
bad_weights["qkv_gate"] = bad_qkv
del state, flush
bad_state = mod.prepare(bad_weights)
remaining_qkv = {f"{layer}:{m}": mod._fmt(choice) for (layer, m), choice in bad_state["table"].items()
                 if layer == "qkv_gate" and m <= 16}
compressed_qkv = [key for (layer, m), choice in bad_state["table"].items()
                  if layer == "qkv_gate" and choice[0] == "lskc"]
results["nonfinite_prepare_guard"] = {
    "qkv_gate_absent_from_compressed_state": "qkv_gate" not in bad_state.get("lc", {}),
    "compressed_qkv_entries": compressed_qkv,
    "qkv_small_m_choices": remaining_qkv,
}
assert not compressed_qkv and "qkv_gate" not in bad_state.get("lc", {})
results["summary"] = {
    "shapes": len(results["shapes"]),
    "total_replays": sum(s["replays"] for s in results["shapes"]),
    "total_passed": sum(s["passed"] for s in results["shapes"]),
    "all_reference_checks_passed": all(not s["failures"] for s in results["shapes"]),
    "nonfinite_full_prepare_falls_back": not compressed_qkv,
}
with open(RESULTS, "w") as f:
    json.dump(results, f, indent=2)
print("SUMMARY", json.dumps(results["summary"]), flush=True)
print("NONFINITE_GUARD", json.dumps(results["nonfinite_prepare_guard"]), flush=True)
print("WROTE", RESULTS, flush=True)
