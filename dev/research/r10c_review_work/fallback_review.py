import importlib.util
import json
import os
import sys
import time

import torch
import torch.utils.cpp_extension

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "dev/r5"))
import reference
import mock_libs

mock_libs.install()
spec = importlib.util.spec_from_file_location("r10c_fallback_review", os.path.join(ROOT, "dev/r10/cand_r10_c.py"))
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
real_load_inline = torch.utils.cpp_extension.load_inline


def fault_injecting_load_inline(name, *args, **kwargs):
    if name.startswith("okc_lt_"):
        raise RuntimeError("injected late cuBLASLt build failure")
    return real_load_inline(name, *args, **kwargs)


torch.utils.cpp_extension.load_inline = fault_injecting_load_inline
weights = reference.generate_weights(777)
weights["qkv_gate"] = (weights["qkv_gate"].float() * 2.0**40).to(torch.bfloat16)
assert bool(torch.isfinite(weights["qkv_gate"]).all())
t0 = time.time()
state = mod.prepare({k: v.clone() for k, v in weights.items()})
prepare_seconds = time.time() - t0
assert prepare_seconds < 300, prepare_seconds
assert mod._LT["mod"] is None and "injected late cuBLASLt build failure" in mod._LT["err"]
assert "lt" not in state
assert not any(choice[0] == "lt" for choice in state["table"].values())
assert "qkv_gate" not in state.get("lz", {})
assert "qkv_gate" not in state.get("lc", {})
assert state["qkv_gate"].dtype == torch.bfloat16
assert not any(choice[0] in ("lzk", "lskc") for (layer, m), choice in state["table"].items() if layer == "qkv_gate")
for key, choice in mod.LZK_TABLE.items():
    if key[0] != "qkv_gate":
        assert state["table"][key][0] == "lzk", (key, state["table"][key])

results = {"prepare_seconds": prepare_seconds, "lt_build_error": mod._LT["err"], "qkv_plain_bf16": True,
           "lt_choices": 0, "shapes": []}
flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")
cases = [("qkv_gate", m) for m in (1, 8, 16, 32, 127, 128, 129, 256)]
cases += [("pooler", 128), ("pooler", 256)]
total_bad = 0
for layer, m in cases:
    initial = reference.generate_input(m, layer, seed=919 + m)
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
    bad = 0
    for r in range(5):
        fresh = reference.generate_input(m, layer, seed=7919 * m + r, dist="outliers" if r == 4 else "normal")
        static["x"].copy_(fresh["x"])
        flush.fill_(float(r + 1))
        graph.replay()
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(fresh, output, weights)
        bad += not ok
    total_bad += bad
    bucket = next((b for b in mod.M_BUCKETS if m <= b), None)
    choice = state["table"].get((layer, bucket))
    results["shapes"].append({"layer": layer, "m": m, "choice": mod._fmt(choice), "replays": 5, "bad": bad})
    print(f"FALLBACK_REPLAY {layer} m={m} choice={mod._fmt(choice)} bad={bad}", flush=True)
    del graph, output, static
results["total_bad"] = total_bad
with open(os.path.join(os.path.dirname(__file__), "fallback_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"FALLBACK_REVIEW {'ALL OK' if not total_bad else str(total_bad) + ' BAD'} prepare={prepare_seconds:.1f}s", flush=True)
sys.exit(1 if total_bad else 0)
