import importlib.util
import json
import os
import sys
import time

import torch
import torch.utils.cpp_extension

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
WORK = os.path.join(ROOT, "dev/research/r10d_review_work")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "dev/r5"))
import reference
import mock_libs

mock_libs.install()
MODE = os.environ.get("REPLAY_MODE", "normal")
assert MODE in ("normal", "lzk_failure")
spec = importlib.util.spec_from_file_location(f"r10d_replay_{MODE}", os.path.join(ROOT, "dev/r10/cand_r10_d.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._set_smem_caps()
real_lsk = mod._lsk_build()
real_rk = mod._rk_build()
assert real_lsk is not None, mod._LSK_ERR
assert real_rk is not None, mod._RK_ERR


class OccupancyProxy:
    def __init__(self, real):
        self.real = real

    def __getattr__(self, name):
        fn = getattr(self.real, name)
        if name.endswith("_occupancy"):
            return lambda *args: (10**9 if fn(*args) > 0 else fn(*args))
        return fn


mod._LSK = OccupancyProxy(real_lsk)
if MODE == "normal":
    real_lzk = mod._lzk_build()
    assert real_lzk is not None, mod._LZK_ERR
    mod._LZK = OccupancyProxy(real_lzk)

real_load_inline = torch.utils.cpp_extension.load_inline
injection_hits = []


def fault_injecting_load_inline(*args, **kwargs):
    name = kwargs.get("name", args[0] if args else None)
    if name == "okc_lzk":
        injection_hits.append(name)
        raise RuntimeError("injected lzk build failure")
    return real_load_inline(*args, **kwargs)


weights = reference.generate_weights(1234)
t0 = time.time()
if MODE == "lzk_failure":
    torch.utils.cpp_extension.load_inline = fault_injecting_load_inline
try:
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
finally:
    torch.utils.cpp_extension.load_inline = real_load_inline
prepare_seconds = time.time() - t0
assert prepare_seconds < 300, prepare_seconds
assert mod._LT["mod"] is not None, mod._LT["err"]
if MODE == "lzk_failure":
    assert injection_hits == ["okc_lzk"], injection_hits
    assert mod._LZK is None and "injected lzk build failure" in mod._LZK_ERR
    assert not any(choice[0] == "lzk" for choice in state["table"].values())
    expected_compressed = dict(mod.LSKC_TABLE)
else:
    expected_compressed = dict(mod.LSKC_TABLE)
    expected_compressed.update(mod.LZK_TABLE)
missing = []
for key, choice in expected_compressed.items():
    if state["table"].get(key) != choice:
        missing.append({"key": str(key), "expected": repr(choice), "actual": repr(state["table"].get(key))})
assert not missing, missing

layers = ("qkv_gate", "o", "pooler", "unpooler", "router")
scored_ms = (1, 8, 16, 32, 128, 256)
nearby_ms = (2, 3, 7, 9, 15, 17, 31, 33, 64, 127, 129, 255, 257)
ms = tuple(sorted(set(scored_ms + nearby_ms)))
reps = 20
flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")
results = {
    "mode": MODE, "prepare_seconds": prepare_seconds,
    "expected_compressed_adopted": len(expected_compressed), "missing": missing,
    "lzk_error": mod._LZK_ERR if MODE == "lzk_failure" else "",
    "device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
    "scored_ms": scored_ms, "nearby_ms": nearby_ms, "layers": layers, "replays_per_shape": reps,
    "cold_l2_bytes": flush.numel() * flush.element_size(), "shapes": [],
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
            if graph_out.dtype != expected_dtype or tuple(graph_out.shape) != (m, fresh["config"]["n"]):
                bad_messages.append({"replay": r, "message": "output shape/dtype changed"})
                continue
            ok, msg = reference.check_implementation(fresh, graph_out, weights)
            if not ok:
                bad_messages.append({"replay": r, "message": msg})
        total_bad += len(bad_messages)
        bucket = next((b for b in mod.M_BUCKETS if m <= b), None)
        choice = state["table"].get((layer, bucket))
        row = {"layer": layer, "m": m, "scored": m in scored_ms,
               "table_choice": mod._fmt(choice) if choice else "default",
               "replays": reps, "bad": len(bad_messages), "messages": bad_messages[:3]}
        results["shapes"].append(row)
        print(f"REPLAY mode={MODE} {layer} m={m} choice={row['table_choice']} reps={reps} bad={len(bad_messages)}", flush=True)
        if bad_messages:
            print(json.dumps(bad_messages[:3]), flush=True)
        del graph, graph_out, static
    torch.cuda.empty_cache()

results["total_shapes"] = len(results["shapes"])
results["total_replays"] = len(results["shapes"]) * reps
results["total_bad"] = total_bad
results["seconds"] = time.time() - t0
with open(os.path.join(WORK, f"replay_{MODE}.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"REPLAY_REVIEW mode={MODE} {'ALL OK' if not total_bad else str(total_bad) + ' BAD'} "
      f"shapes={len(results['shapes'])} replays={results['total_replays']} prepare={prepare_seconds:.1f}s total={results['seconds']:.1f}s", flush=True)
sys.exit(1 if total_bad else 0)
