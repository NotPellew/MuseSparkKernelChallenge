import hashlib
import json
import os

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
WORK = os.path.join(ROOT, "dev/research/r11a_review_work")
LAYERS = ("qkv_gate", "o", "pooler", "unpooler", "router")
MS = (1, 8, 16, 32, 128, 256, 2, 3, 7, 9, 15, 17, 31, 33, 47, 48, 64, 65, 96, 112, 127, 129, 192, 240, 255, 257, 300, 512)
EXPECTED = {(layer, m) for layer in LAYERS for m in MS}
TAGS = ("normal", "fail_lzk", "fail_lt", "fail_lsk", "fail_rk", "fail_all")
results = {}
for tag in TAGS:
    with open(os.path.join(WORK, tag + ".json")) as f:
        r = json.load(f)
    results[tag] = r
    actual = {(s["layer"], s["m"]) for s in r["shapes"]}
    assert actual == EXPECTED, (tag, "shape coverage", EXPECTED - actual, actual - EXPECTED)
    assert len(r["shapes"]) == 140
    assert r["checks_run"] == (510 if tag == "normal" else 140), (tag, r["checks_run"])
    for key in ("bad_replays", "routing_mismatches", "baseline_bit_mismatches", "graph_failures"):
        assert r[key] == 0, (tag, key, r[key])
    assert r["prepare_under_300"] and r["prepare_s"] < 300, (tag, r["prepare_s"])
    assert len(r["m0"]) == 5
    for edge in r["m0"]:
        if edge["layer"] != "router":
            assert edge["bit_identical"], (tag, edge)
        else:
            assert edge["bit_identical"] or "lsk_launch" in edge["eager_error"], (tag, edge)
    expected_bit_checks = 240 if tag == "normal" else 124 + 2 * int(r["m0"][-1]["bit_identical"])
    assert r["baseline_bit_checks"] == expected_bit_checks, (tag, r["baseline_bit_checks"], expected_bit_checks)
for layer in LAYERS:
    w = results["normal"]["plain_weights"][layer]
    assert w["resident"] and w["contiguous"] and w["bit_identical_to_given"]
assert results["normal"]["frozen_adoption"] == {"expected": 9, "missing": []}
assert not results["normal"]["m0"][-1]["bit_identical"]
assert "m=0 n=256: cuda error 1" in results["normal"]["m0"][-1]["eager_error"]
for tag in TAGS[1:]:
    log = open(os.path.join(WORK, tag + ".log")).read()
    expected_failures = 4 if tag == "fail_all" else 1
    assert log.count("simulated late build failure") == expected_failures, (tag, log.count("simulated late build failure"))
cand = open(os.path.join(ROOT, "dev/r11/cand_r11_a.py"), "rb").read()
base = open(os.path.join(ROOT, "dev/r10/cand_r10_d.py"), "rb").read()
assert cand.startswith(base)
summary = {
    "verdict": "NEEDS FIX",
    "issue": "router m=0 takes old bucket-1 lsk and raises cuda error 1 instead of returning SGLang's empty FP32 output",
    "runs": {tag: {"prepare_s": r["prepare_s"], "reference_checks": r["checks_run"],
                   "baseline_bit_checks": r["baseline_bit_checks"], "m0_failures": r["m0_failures"]}
             for tag, r in results.items()},
    "total_reference_checks": sum(r["checks_run"] for r in results.values()),
    "total_baseline_bit_checks": sum(r["baseline_bit_checks"] for r in results.values()),
    "all_positive_m_replays_passed": True,
    "all_prepare_times_under_300": True,
    "plain_weights_bit_identical_and_resident": True,
    "unique_state_storage_mib": results["normal"]["unique_state_storage_mib"],
    "candidate_md5_after_review": hashlib.md5(cand).hexdigest(),
    "base_md5_after_review": hashlib.md5(base).hexdigest(),
}
with open(os.path.join(WORK, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2, sort_keys=True)
print(json.dumps(summary, indent=2, sort_keys=True))
print("ALL_REQUESTED_REVIEW_CHECKS_COMPLETED")
