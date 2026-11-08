"""Step 1: the frozen Part A artifact's sha256 equals the recorded bounds_sha256 (T3; the run's own .sha256 file), and its
values equal the run summary's part_a (summary.json) and SUMMARY.md. Read-only."""
import hashlib, json, sys
from pathlib import Path
R = Path("h200/results/m0e_20261108T210612Z/raw_results")
want = "4282a3a6ce5fb149cd40d7f2555134d00d18da946ecf53f36270927b4a7b0089"
b = (R / "10_part_a/small_bounds.json").read_bytes()
art = json.loads(b)
summ = json.loads((R / "summary.json").read_text())
md = (R / "SUMMARY.md").read_text()
res = {
    "artifact_sha256": hashlib.sha256(b).hexdigest(),
    "sha256_equals_recorded": hashlib.sha256(b).hexdigest() == want,
    "sha256_equals_run_sha256_file": (R / "10_part_a/small_bounds.sha256").read_text().strip() == want,
    "summary_verdict": [summ["verdict"], summ["exit"], summ["findings"]],
    "artifact_equals_summary_part_a": art == summ["part_a"],
    "bias_bound": art["bias"]["bound"], "excess_bound": art["excess"]["bound"],
    "bias_bound_hex": float(art["bias"]["bound"]).hex(), "excess_bound_hex": float(art["excess"]["bound"]).hex(),
    "bounds_equal_T3": (art["bias"]["bound"], art["excess"]["bound"]) == (0.06405495968386096, 0.002690368899343709),
    "summary_md_names_both": repr(art["bias"]["bound"]) in md and repr(art["excess"]["bound"]) in md,
    "separable": art["separable"], "patch_md5": art["patch_md5"], "cuda_sha256": art["cuda_sha256"],
}
print(json.dumps(res, indent=1))
ok = all(res[k] for k in ("sha256_equals_recorded", "sha256_equals_run_sha256_file", "artifact_equals_summary_part_a",
                          "bounds_equal_T3", "summary_md_names_both", "separable")) and res["summary_verdict"] == ["PASS", 0, []]
print("STEP1", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
