import importlib.util
import json
import os
import resource
import sys
import time

import torch
import torch.utils.cpp_extension

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
WORK = os.path.join(ROOT, "dev/research/r10d_review_work")
LABEL = os.environ.get("CAND_LABEL")
CACHE_MODE = os.environ.get("RESOURCE_CACHE")
assert LABEL in ("c", "d") and CACHE_MODE in ("cold", "warm")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "dev/r5"))
import reference
import mock_libs

mock_libs.install()
path = os.path.join(ROOT, f"dev/r10/cand_r10_{LABEL}.py")
spec = importlib.util.spec_from_file_location(f"r10{LABEL}_resource_{CACHE_MODE}", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def storage_stats(obj):
    storages = {}
    seen_containers = set()

    def walk(value):
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            key = (str(value.device), storage.data_ptr())
            storages[key] = (storage.nbytes(), str(value.device))
            return
        if isinstance(value, dict):
            if id(value) in seen_containers:
                return
            seen_containers.add(id(value))
            for key, item in value.items():
                walk(key)
                walk(item)
            return
        if isinstance(value, (list, tuple, set, frozenset)):
            if id(value) in seen_containers:
                return
            seen_containers.add(id(value))
            for item in value:
                walk(item)

    walk(obj)
    by_device = {}
    for nbytes, device in storages.values():
        by_device[device] = by_device.get(device, 0) + nbytes
    return {"unique_storages": len(storages), "bytes_by_device": by_device,
            "total_bytes": sum(nbytes for nbytes, device in storages.values())}


class OccupancyProxy:
    def __init__(self, real):
        self.real = real

    def __getattr__(self, name):
        fn = getattr(self.real, name)
        if name.endswith("_occupancy"):
            return lambda *args: (10**9 if fn(*args) > 0 else fn(*args))
        return fn


real_load_inline = torch.utils.cpp_extension.load_inline


def occupancy_load_inline(*args, **kwargs):
    name = kwargs.get("name", args[0] if args else None)
    built = real_load_inline(*args, **kwargs)
    return OccupancyProxy(built) if name in ("okc_lskc", "okc_lzk") else built


torch.cuda.empty_cache()
weights = reference.generate_weights(1234)
torch.cuda.synchronize()
start_allocated = torch.cuda.memory_allocated()
start_reserved = torch.cuda.memory_reserved()
torch.cuda.reset_peak_memory_stats()
torch.utils.cpp_extension.load_inline = occupancy_load_inline
t0 = time.time()
try:
    state = mod.prepare(weights)
finally:
    torch.utils.cpp_extension.load_inline = real_load_inline
prepare_seconds = time.time() - t0
torch.cuda.synchronize()
final_allocated = torch.cuda.memory_allocated()
final_reserved = torch.cuda.memory_reserved()
peak_allocated = torch.cuda.max_memory_allocated()
peak_reserved = torch.cuda.max_memory_reserved()
state_storage = storage_stats(state)
weights_storage = storage_stats(weights)
properties = torch.cuda.get_device_properties(0)
result = {
    "candidate": LABEL, "path": path, "cache_mode": CACHE_MODE,
    "prepare_seconds": prepare_seconds, "device": torch.cuda.get_device_name(),
    "capability": list(torch.cuda.get_device_capability()), "device_total_bytes": properties.total_memory,
    "start_allocated_bytes": start_allocated, "start_reserved_bytes": start_reserved,
    "final_allocated_bytes": final_allocated, "final_reserved_bytes": final_reserved,
    "peak_allocated_bytes": peak_allocated, "peak_reserved_bytes": peak_reserved,
    "prepare_allocated_growth_bytes": final_allocated - start_allocated,
    "temporary_above_final_allocated_bytes": peak_allocated - final_allocated,
    "temporary_above_start_allocated_bytes": peak_allocated - start_allocated,
    "state_storage": state_storage, "input_weights_storage": weights_storage,
    "state_additional_storage_bytes": state_storage["total_bytes"] - weights_storage["total_bytes"],
    "host_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    "compressed_choices": {str(key): mod._fmt(choice) for key, choice in sorted(state["table"].items())
                            if choice[0] in ("lzk", "lskc")},
}
assert prepare_seconds < 300, prepare_seconds
out = os.path.join(WORK, f"resource_{CACHE_MODE}_{LABEL}.json")
with open(out, "w") as f:
    json.dump(result, f, indent=2)
print("RESOURCE_RESULT " + json.dumps(result), flush=True)
