import importlib.util
import json
import os
import sys
import time

import torch

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "dev/r5"))
import reference
import mock_libs

mock_libs.install()
spec = importlib.util.spec_from_file_location("r10c_replay_review", os.path.join(ROOT, "dev/r10/cand_r10_c.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._set_smem_caps()
real_lsk, real_lzk = mod._lsk_build(), mod._lzk_build()
assert real_lsk is not None and real_lzk is not None


class OccupancyProxy:
    def __init__(self, real):
        self.real = real

    def __getattr__(self, name):
        fn = getattr(self.real, name)
        if name.endswith("_occupancy"):
            return lambda *args: (10**9 if fn(*args) > 0 else fn(*args))
        return fn


mod._LSK, mod._LZK = OccupancyProxy(real_lsk), OccupancyProxy(real_lzk)
weights = reference.generate_weights(1234)
t0 = time.time()
state = mod.prepare({k: v.clone() for k, v in weights.items()})
prepare_seconds = time.time() - t0
assert prepare_seconds < 300, prepare_seconds

wanted = dict(mod.LZK_TABLE)
wanted.update(mod.LSKC_TABLE)
missing = [key for key, choice in wanted.items() if state["table"].get(key, (None,))[0] != choice[0]]
assert not missing, missing
frozen_lt = {}
for key in mod.LT_FROZEN:
    choice = state["table"].get(key)
    frozen_lt[str(key)] = {"choice": mod._fmt(choice), "adopted": choice[0] == "lt"}
lt_workspace = None
if state.get("lt") is not None:
    needs = []
    for blob in state["lt"]["algos"].values():
        needs.append(int(blob[64:].view(torch.int64)[0]))
    lt_workspace = {"allocated_bytes": state["lt"]["ws"].numel(), "required_bytes": needs}
    assert all(0 <= need <= state["lt"]["ws"].numel() for need in needs)

layers = ("qkv_gate", "o", "pooler", "unpooler", "router")
scored_ms = (1, 8, 16, 32, 128, 256)
nearby_ms = (2, 3, 7, 9, 15, 17, 31, 33, 64, 127, 129, 255, 257)
ms = tuple(sorted(set(scored_ms + nearby_ms)))
reps = 20
flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")
results = {
    "prepare_seconds": prepare_seconds, "frozen_compressed_adopted": len(wanted),
    "frozen_compressed_missing": missing, "lt": frozen_lt, "lt_workspace": lt_workspace,
    "device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
    "scored_ms": scored_ms, "nearby_ms": nearby_ms, "layers": layers, "replays_per_shape": reps,
    "shapes": [],
}
total_bad = 0
for layer in layers:
    for m in ms:
        initial = reference.generate_input(m, layer, seed=5000 + m)
        static = {"x": initial["x"].clone(), "config": initial["config"]}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            mod.kernel_fn(static, state)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = mod.kernel_fn(static, state)
        expected_dtype = torch.float32 if layer == "router" else torch.bfloat16
        assert graph_out.dtype == expected_dtype
        assert tuple(graph_out.shape) == (m, initial["config"]["n"])
        bad_messages = []
        for r in range(reps):
            fresh = reference.generate_input(m, layer, seed=1000003 * m + 101 * r + len(layer),
                                             dist="outliers" if r % 4 == 3 else "normal")
            static["x"].copy_(fresh["x"])
            flush.fill_(float(r + 1))
            graph.replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(fresh, graph_out, weights)
            if not ok:
                bad_messages.append({"replay": r, "message": msg})
        total_bad += len(bad_messages)
        bucket = next((b for b in mod.M_BUCKETS if m <= b), None)
        choice = state["table"].get((layer, bucket))
        row = {"layer": layer, "m": m, "scored": m in scored_ms, "table_choice": mod._fmt(choice) if choice else "default",
               "replays": reps, "bad": len(bad_messages), "messages": bad_messages[:3]}
        results["shapes"].append(row)
        print(f"REPLAY {layer} m={m} choice={row['table_choice']} reps={reps} bad={len(bad_messages)}", flush=True)
        if bad_messages:
            print(json.dumps(bad_messages[:3]), flush=True)
        del graph, graph_out, static
    torch.cuda.empty_cache()

results["total_shapes"] = len(results["shapes"])
results["total_replays"] = len(results["shapes"]) * reps
results["total_bad"] = total_bad
results["seconds"] = time.time() - t0
with open(os.path.join(os.path.dirname(__file__), "replay_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"REPLAY_REVIEW {'ALL OK' if not total_bad else str(total_bad) + ' BAD'} shapes={len(results['shapes'])} "
      f"replays={results['total_replays']} prepare={prepare_seconds:.1f}s total={results['seconds']:.1f}s", flush=True)
sys.exit(1 if total_bad else 0)
