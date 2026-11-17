"""check_patch.py's rule constants against an organizer serving_api.json snapshot (read as data).

usage: python3 -I -B rules_vs_api.py <check_patch.py> <serving_api.json>
Exit 0 iff every constant equals the API's value (forbidden words: same set and order)."""
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("check_patch_under_test", sys.argv[1])
cp = importlib.util.module_from_spec(spec); sys.modules[spec.name] = cp; spec.loader.exec_module(cp)
r = json.load(open(sys.argv[2], encoding="utf-8"))["rules"]
rows = [("allowed_prefix", cp.PREFIX, r["allowed_prefix"]),
        ("forbidden_prefixes", [cp.DENY_PREFIX], r["forbidden_prefixes"]),
        ("allowed_suffixes", list(cp.ALLOWED_EXT), r["allowed_suffixes"]),
        ("max_patch_bytes", cp.MAX_BYTES, r["max_patch_bytes"]),
        ("max_line_chars", cp.MAX_LINE, r["max_line_chars"]),
        ("forbidden_words (count, order)", list(cp._FORBIDDEN), r["forbidden_words"])]
bad = 0
for name, ours, api in rows:
    ok = ours == api
    bad += not ok
    shown = f"{len(ours)} entries" if name.startswith("forbidden_words") else repr(ours)
    print(f"{'EQUAL   ' if ok else 'DIFFERS '} {name}: check_patch {shown}" + ("" if ok else f" | api {len(api) if isinstance(api, list) else api!r}"))
print("summary rules not machine-checkable here (review only):", len(r.get("summary", [])), "lines")
print("RESULT", "ALL EQUAL" if not bad else f"{bad} DIFFER")
sys.exit(1 if bad else 0)
