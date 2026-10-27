import copy
import gc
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
CAND_C = os.path.join(ROOT, "dev/r10/cand_r10_c.py")
CAND_D = os.path.join(ROOT, "dev/r10/cand_r10_d.py")
BOARD = os.path.join(ROOT, "dev/cz7/cand_cz7_f3.py")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OccupancyProxy:
    def __init__(self, real):
        self.real = real

    def __getattr__(self, name):
        fn = getattr(self.real, name)
        if name.endswith("_occupancy"):
            return lambda *args: (10**9 if fn(*args) > 0 else fn(*args))
        return fn


def prepare_module(name, path, weights, build_lzk=True, fail_lzk_build=False, fail_check=None):
    mod = load(name, path)
    mod._set_smem_caps()
    real_lsk = mod._lsk_build()
    real_rk = mod._rk_build()
    assert real_lsk is not None, mod._LSK_ERR
    assert real_rk is not None, mod._RK_ERR
    mod._LSK = OccupancyProxy(real_lsk)
    if build_lzk:
        real_lzk = mod._lzk_build()
        assert real_lzk is not None, mod._LZK_ERR
        mod._LZK = OccupancyProxy(real_lzk)
    real_load_inline = torch.utils.cpp_extension.load_inline
    injection_hits = []
    real_check = getattr(mod, "_lzk_check", None)

    def fault_injecting_load_inline(*args, **kwargs):
        name_ = kwargs.get("name", args[0] if args else None)
        if fail_lzk_build and name_ == "okc_lzk":
            injection_hits.append("build")
            raise RuntimeError("injected lzk build failure")
        return real_load_inline(*args, **kwargs)

    def checking(c, layer, m, n, state, weights_, gen):
        if fail_check == (layer, m):
            injection_hits.append((layer, m))
            return "injected single-entry correctness-check failure"
        return real_check(c, layer, m, n, state, weights_, gen)

    if fail_lzk_build:
        torch.utils.cpp_extension.load_inline = fault_injecting_load_inline
    if fail_check is not None:
        assert real_check is not None
        mod._lzk_check = checking
    t0 = time.time()
    try:
        state = mod.prepare(weights)
        seconds = time.time() - t0
        if hasattr(mod, "_lt_module"):
            lt_mod = mod._lt_module()
            assert lt_mod is not None, mod._LT["err"]
    finally:
        torch.utils.cpp_extension.load_inline = real_load_inline
    if fail_lzk_build:
        assert injection_hits == ["build"], injection_hits
        assert mod._LZK is None and "injected lzk build failure" in mod._LZK_ERR
    if fail_check is not None:
        assert injection_hits == [fail_check], injection_hits
    assert seconds < 300, seconds
    return mod, state, seconds


def raw_table(state):
    return copy.deepcopy(state["table"])


def printable_table(mod, table):
    return [{"layer": layer, "m": m, "choice": mod._fmt(choice), "raw": repr(choice)}
            for (layer, m), choice in sorted(table.items())]


def table_mismatches(expected, actual):
    rows = []
    for key in sorted(set(expected) | set(actual)):
        if expected.get(key) != actual.get(key):
            rows.append({"key": str(key), "expected": repr(expected.get(key)), "actual": repr(actual.get(key))})
    return rows


def release(mod, state):
    del mod, state
    gc.collect()
    torch.cuda.empty_cache()


results = {"device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
           "seed": 778, "scenarios": []}
failures = []
weights = reference.generate_weights(778)

print("PREPARE healthy r10_c", flush=True)
mod_c, state_c, sec_c = prepare_module("r10d_dispatch_healthy_c", CAND_C, weights)
table_c = raw_table(state_c)
results["healthy_c"] = {"prepare_seconds": sec_c, "adoption": printable_table(mod_c, table_c)}
print("ADOPTION_TABLE_r10_c " + json.dumps(results["healthy_c"]["adoption"]), flush=True)
release(mod_c, state_c)

print("PREPARE healthy r10_d", flush=True)
mod_d, state_d, sec_d = prepare_module("r10d_dispatch_healthy_d", CAND_D, weights)
table_d = raw_table(state_d)
results["healthy_d"] = {"prepare_seconds": sec_d, "adoption": printable_table(mod_d, table_d)}
print("ADOPTION_TABLE_r10_d " + json.dumps(results["healthy_d"]["adoption"]), flush=True)
healthy_mismatches = table_mismatches(table_c, table_d)
results["healthy_table_mismatches"] = healthy_mismatches
if healthy_mismatches:
    failures.append({"healthy_table": healthy_mismatches})
wanted = dict(mod_d.LSKC_TABLE)
wanted.update(mod_d.LZK_TABLE)
missing_adoption = [str(key) for key, choice in wanted.items() if table_d.get(key, (None,))[0] != choice[0]]
results["healthy_frozen_compressed_missing"] = missing_adoption
if missing_adoption:
    failures.append({"healthy_adoption": missing_adoption})
release(mod_d, state_d)

print("PREPARE board cz7_f3", flush=True)
mod_b, state_b, sec_b = prepare_module("r10d_dispatch_board", BOARD, weights, build_lzk=False)
table_board = raw_table(state_b)
results["board"] = {"prepare_seconds": sec_b, "adoption": printable_table(mod_b, table_board)}
print("ADOPTION_TABLE_cz7_f3 " + json.dumps(results["board"]["adoption"]), flush=True)
release(mod_b, state_b)

print("PREPARE r10_d with whole lzk build failure", flush=True)
mod_f, state_f, sec_f = prepare_module("r10d_dispatch_lzk_build_failure", CAND_D, weights,
                                        build_lzk=False, fail_lzk_build=True)
table_failure = raw_table(state_f)
results["lzk_build_failure"] = {"prepare_seconds": sec_f, "lzk_error": mod_f._LZK_ERR,
                                "adoption": printable_table(mod_f, table_failure)}
print("ADOPTION_TABLE_r10_d_LZK_BUILD_FAILURE " + json.dumps(results["lzk_build_failure"]["adoption"]), flush=True)
full_mismatches = table_mismatches(table_board, table_failure)
results["full_table_vs_board_mismatches"] = full_mismatches
if full_mismatches:
    failures.append({"lzk_build_failure_full_table": full_mismatches})
for key, board_choice in mod_f.LSKC_TABLE.items():
    actual = table_failure.get(key)
    if actual != board_choice:
        failures.append({"board_lskc_not_restored": str(key), "expected": repr(board_choice), "actual": repr(actual)})
expected_unp32 = table_board[("unpooler", 32)]
results["unpooler32_board_incumbent"] = repr(expected_unp32)
release(mod_f, state_f)

results["single_entry_failures"] = []
# The eight targets are taken from the artifact, not retyped.
lzk_targets = sorted(mod_d.LZK_TABLE)
for index, target in enumerate(lzk_targets):
    print(f"PREPARE r10_d with single lzk check failure {target} ({index + 1}/{len(lzk_targets)})", flush=True)
    mod_i, state_i, sec_i = prepare_module(f"r10d_dispatch_entry_failure_{index}", CAND_D, weights, fail_check=target)
    table_i = raw_table(state_i)
    expected = copy.deepcopy(table_d)
    expected[target] = table_failure[target]
    mismatches = table_mismatches(expected, table_i)
    changed_vs_healthy = [key for key in sorted(set(table_d) | set(table_i)) if table_d.get(key) != table_i.get(key)]
    row = {"target": str(target), "prepare_seconds": sec_i,
           "fallback": mod_i._fmt(table_i[target]), "fallback_raw": repr(table_i[target]),
           "changed_vs_healthy": [str(key) for key in changed_vs_healthy],
           "expected_fallback": repr(table_failure[target]), "mismatches": mismatches}
    results["single_entry_failures"].append(row)
    print("SINGLE_ENTRY_FAILURE " + json.dumps(row), flush=True)
    if mismatches or changed_vs_healthy != [target]:
        failures.append({"single_entry": str(target), "mismatches": mismatches,
                         "changed_vs_healthy": changed_vs_healthy})
    release(mod_i, state_i)

results["failure_count"] = len(failures)
results["failures"] = failures
with open(os.path.join(WORK, "dispatch_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"DISPATCH_REVIEW {'ALL OK' if not failures else str(len(failures)) + ' FAILURES'} "
      f"healthy_c={sec_c:.1f}s healthy_d={sec_d:.1f}s board={sec_b:.1f}s lzk_failure={sec_f:.1f}s", flush=True)
sys.exit(1 if failures else 0)
