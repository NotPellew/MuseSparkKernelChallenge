"""Real analyzer CLI binds new per-launch/mapping fields; synthetic reports only."""
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "v2"
sys.dont_write_bytecode = True
sys.path.insert(0, str(OLD / "tests"))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    t = load("legacy_analyzer_cases", OLD / "tests/test_analyze_v2.py")
    t.fx = load("new_receipt_fixtures", HERE / "fixtures_v2.py")
    t.AN = str(HERE.parent / "prof_analyze_v2.py")
    result = []
    result.append(t.expect("v22_bound_valid_control", 0, lambda out: t.build(out)))
    cases = [
        ("missing_schema", lambda m: m.pop("schema")),
        ("missing_first_launch", lambda m: m["profiled_checks"].pop(0)),
        ("duplicate_launch", lambda m: m["profiled_checks"].append(m["profiled_checks"][0])),
        ("first_launch_wrong_K", lambda m: m["profiled_checks"][0].update(numeric_ok=False)),
        ("first_launch_bad_metadata", lambda m: m["profiled_checks"][0].update(meta_unchanged=False)),
        ("wrong_marker", lambda m: m["profiled_checks"][0].update(marker_grid=999)),
        ("raw_missing_identity", lambda m: m["profiled_checks"][0].update(raw_sha256=None)),
        ("raw_boolean_extent", lambda m: m["profiled_checks"][0].update(raw_bytes=True)),
        ("warm_as_profiled", lambda m: m["warm"]["3"].update(profiled=True)),
        ("count_contradiction", lambda m: m["profiled_check_counts"].update(checked=8)),
        ("history_corrupted", lambda m: m["post_checks"]["3"].update(cache_history_rows_changed=1)),
        ("new_mid_binary", lambda m: m["receipt_mid"].update(fail=["new lib during profile"])),
        ("late_binary_change", lambda m: m["receipt_post"]["files"]["/synthetic/okc_moe_main.so"].update(sha256="c" * 64)),
        ("unmapped_main", lambda m: m["ext_main"].update(mapped=False)),
        ("wrong_main_hash", lambda m: m["ext_main"].update(mapped_sha256="c" * 64)),
        ("nonisolated_child", lambda m: m.update(python_isolated=False)),
        ("phase_missing", lambda m: m["events"].remove("profiler_stop")),
        ("absent_receipt_scope", lambda m: m.pop("receipt_scope")),
    ]
    for label, mutation in cases:
        def after(out, mutation=mutation):
            p = Path(out) / "B_L6F.manifest.json"
            m = json.loads(p.read_text())
            mutation(m)
            p.write_text(json.dumps(m))
            t._rehash(out)
        result.append(t.expect(label, 3, lambda out: t.build(out, after=after)))
    assert all(result)
    (HERE / "binding_results.json").write_text(json.dumps({"world": "SYNTHETIC_CPU_ONLY", "pass": len(result),
                                                           "failed": 0}, indent=2) + "\n")
    print(f"BINDING {len(result)}/{len(result)} PASS (no hardware qualification)")


if __name__ == "__main__":
    main()
