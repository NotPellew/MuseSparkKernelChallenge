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


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = load("r10c_lzk_failure", os.path.join(ROOT, "dev/r10/cand_r10_c.py"))
board = load("cz7_board_for_lzk_failure", os.path.join(ROOT, "dev/cz7/cand_cz7_f3.py"))
mod._set_smem_caps()
real_lsk = mod._lsk_build()
assert real_lsk is not None


class OccupancyProxy:
    def __init__(self, real):
        self.real = real

    def __getattr__(self, name):
        fn = getattr(self.real, name)
        if name.endswith("_occupancy"):
            return lambda *args: (10**9 if fn(*args) > 0 else fn(*args))
        return fn


mod._LSK = OccupancyProxy(real_lsk)
real_load_inline = torch.utils.cpp_extension.load_inline


def fail_lzk(name, *args, **kwargs):
    if name == "okc_lzk":
        raise RuntimeError("injected lzk build failure")
    return real_load_inline(name, *args, **kwargs)


torch.utils.cpp_extension.load_inline = fail_lzk
weights = reference.generate_weights(778)
t0 = time.time()
state = mod.prepare({k: v.clone() for k, v in weights.items()})
seconds = time.time() - t0
assert seconds < 300
assert mod._LZK is None and "injected lzk build failure" in mod._LZK_ERR
comparison = []
for key, board_choice in sorted(board.LSKC_TABLE.items()):
    actual = state["table"].get(key)
    comparison.append({"key": str(key), "board": mod._fmt(board_choice), "actual": mod._fmt(actual),
                       "board_compressed_restored": actual[0] == "lskc" and actual == board_choice})
missing = [row for row in comparison if not row["board_compressed_restored"]]
results = {"prepare_seconds": seconds, "lzk_error": mod._LZK_ERR, "board_entries": comparison,
           "mismatches": missing}
with open(os.path.join(os.path.dirname(__file__), "lzk_failure_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2), flush=True)
print(f"LZK_FAILURE_BOARD_COMPARISON mismatches={len(missing)}", flush=True)
