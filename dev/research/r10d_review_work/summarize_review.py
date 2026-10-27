import hashlib
import json
import os

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
WORK = os.path.join(ROOT, "dev/research/r10d_review_work")


def load(name):
    with open(os.path.join(WORK, name)) as f:
        return json.load(f)


def digest(path):
    with open(path, "rb") as f:
        data = f.read()
    return {"md5": hashlib.md5(data).hexdigest(), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


delta = load("delta_compile_results.json")
dispatch = load("dispatch_results.json")
lossless = load("lskc_lossless_results.json")
sanitizers = {tool: load(f"lskc_sanitizer_{tool}.json") for tool in ("racecheck", "memcheck", "synccheck")}
replays = {mode: load(f"replay_{mode}.json") for mode in ("normal", "lzk_failure")}
resources = {f"{cache}_{label}": load(f"resource_{cache}_{label}.json")
             for cache in ("cold", "warm") for label in ("c", "d")}
resource_comparison = {}
for cache in ("cold", "warm"):
    c, d = resources[f"{cache}_c"], resources[f"{cache}_d"]
    resource_comparison[cache] = {
        "prepare_seconds_c": c["prepare_seconds"], "prepare_seconds_d": d["prepare_seconds"],
        "prepare_seconds_delta_d_minus_c": d["prepare_seconds"] - c["prepare_seconds"],
        "peak_allocated_delta_mib": (d["peak_allocated_bytes"] - c["peak_allocated_bytes"]) / 2**20,
        "final_allocated_delta_mib": (d["final_allocated_bytes"] - c["final_allocated_bytes"]) / 2**20,
        "state_storage_delta_mib": (d["state_storage"]["total_bytes"] - c["state_storage"]["total_bytes"]) / 2**20,
        "state_additional_storage_delta_mib": (d["state_additional_storage_bytes"] - c["state_additional_storage_bytes"]) / 2**20,
        "peak_c_mib": c["peak_allocated_bytes"] / 2**20, "peak_d_mib": d["peak_allocated_bytes"] / 2**20,
        "final_c_mib": c["final_allocated_bytes"] / 2**20, "final_d_mib": d["final_allocated_bytes"] / 2**20,
        "host_peak_rss_c_mib": c["host_peak_rss_bytes"] / 2**20,
        "host_peak_rss_d_mib": d["host_peak_rss_bytes"] / 2**20,
    }

assert delta["cubin_byte_identical"] and delta["sass_byte_identical"]
assert dispatch["failure_count"] == 0 and not dispatch["healthy_table_mismatches"] and not dispatch["full_table_vs_board_mismatches"]
assert len(dispatch["single_entry_failures"]) == 8
assert all(not row["mismatches"] and len(row["changed_vs_healthy"]) == 1 for row in dispatch["single_entry_failures"])
assert lossless["failure_count"] == 0 and lossless["total_decodes"] == 612368384
assert all(row["bad"] == 0 and row["launches"] == 25 and all(c["covered_at_bucket_m"] for c in row["coverage"])
           for row in sanitizers.values())
assert all(row["total_bad"] == 0 and row["total_shapes"] == 95 and row["total_replays"] == 1900 for row in replays.values())
assert all(row["prepare_seconds"] < 300 for row in resources.values())
assert digest(os.path.join(ROOT, "dev/r10/cand_r10_c.py"))["md5"] == "ded9848d99c32f427bbe23f660283c27"
assert digest(os.path.join(ROOT, "dev/r10/cand_r10_d.py"))["md5"] == "f74a4c3d1d069750dafb74bcd6de4be0"

summary = {
    "artifact_c": digest(os.path.join(ROOT, "dev/r10/cand_r10_c.py")),
    "artifact_d": digest(os.path.join(ROOT, "dev/r10/cand_r10_d.py")),
    "delta": {"unified_diff_hunks": delta["unified_diff_hunks"], "source_differences": list(delta["source_differences"]),
              "cubin_sha256": delta["compiles"][0]["cubin_sha256"], "cubin_byte_identical": True, "sass_byte_identical": True},
    "dispatch": {"healthy_mismatches": len(dispatch["healthy_table_mismatches"]),
                 "full_failure_vs_board_mismatches": len(dispatch["full_table_vs_board_mismatches"]),
                 "single_entry_cases": len(dispatch["single_entry_failures"]),
                 "single_entry_fallbacks": {row["target"]: row["fallback"] for row in dispatch["single_entry_failures"]}},
    "lossless": {"real_cases": len(lossless["real"]), "finite_cases": len(lossless["finite"]),
                 "total_decodes": lossless["total_decodes"]},
    "sanitizers": {tool: {"launches": row["launches"], "bad": row["bad"]} for tool, row in sanitizers.items()},
    "replays": {mode: {"shapes": row["total_shapes"], "replays": row["total_replays"], "bad": row["total_bad"]}
                for mode, row in replays.items()},
    "resources": resource_comparison,
}
with open(os.path.join(WORK, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
print("ALL_REVIEW_CHECKS_OK")
