"""Check the recorded final local run and regenerate the measurements table."""
import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", default="g_final")
    args = cli.parse_args()
    packet = Path(__file__).resolve().parents[1]
    evidence = packet / "evidence"
    read = lambda name: json.loads((evidence / name).read_text())
    checksum = hashlib.md5((packet / "patch.diff").read_bytes()).hexdigest()
    pins = read("stage_pins.json")
    assert checksum == pins["md5"]
    assert checksum in (evidence / args.stage / "patch_md5.log").read_text()
    assert "STAGE1_SUITES PASS (32 of 32)" in (evidence / args.stage / "SUMMARY.txt").read_text()
    assert "NEGATIVE_CONTROLS ALL CAUGHT (47 of 47 run" in (
        evidence / (args.stage + "_controls") / "NEGATIVE_SUMMARY.txt").read_text()
    assert "result   CLEAN" in (evidence / args.stage / "check_patch.log").read_text()
    rules = (evidence / "rules-release.txt").read_text()
    assert checksum in rules and "LIVE_RULES_MATCH" in rules
    assert "HOST_DEVICE_LOAD_PASS" in (evidence / "final-compiler.log").read_text()
    assert "INHERITED_PASS" in (evidence / "final-inherited.log").read_text()
    assert re.search(r"68 passed, .*14 subtests passed", (evidence / "final-upstream.log").read_text())
    gloo = json.loads((evidence / "final-gloo.log").read_text().strip().splitlines()[-1])
    assert gloo["ranks"] == 8 and gloo["shapes"] == [4095, 4096, 4101]
    gloo4 = json.loads((evidence / "final-gloo4.log").read_text().strip().splitlines()[-1])
    assert gloo4["ranks"] == 4 and gloo4["shapes"] == gloo["shapes"]
    assert gloo4["rejected"] == gloo["rejected"]
    assert gloo4["width_break_even_tested"] == gloo["width_break_even_tested"] == 32
    assert {"router_rank_order", "wrong_tap", "leaked_padding",
            "mixed_bucket_tensor_in_list_buffer"}.issubset(gloo["rejected"])
    captures, router, boundary = (read(f) for f in ("rows_capture_results.json", "router_results.json", "boundary_results.json"))
    src = "python/sglang/srt/models/muse_spark.py"
    tested = (Path(os.environ["DEV_JOB_SCRATCH"]) / args.stage / "tree_v2g" / src).read_bytes()
    assert hashlib.md5(tested).hexdigest() == pins["tree"][src]
    assert hashlib.sha256(tested).hexdigest() == captures["inputs"]["E"] == router["source_sha256"]["e"]
    assert captures["shared_buffer_pointer_identity"] and captures["alternating_replays_per_arm"] == 24
    assert sorted(x["T"] for x in captures["rows"]) == [4095, 4096, 8192, 8193]
    assert all(x["E"]["target_boundary_buckets_taken"] == ([x["T"]] if x["T"] >= 4096 else [])
               for x in captures["rows"])
    assert all(x["E"]["queued_replays_vs_eager"] == 2000 for x in captures["rows"])
    assert len(router["cases"]) == 16 and len(router["native_fp32_cases"]) == 4 and router["pass"]
    for record in router["cases"] + router["native_fp32_cases"]:
        assert record["pass"] and all(record[key] for key in
            ("logits_bit_equal", "mixture_bit_equal", "ordered_ids_equal", "packed_bit_equal"))
        assert record["fp64_error_ratio_by_rank"] == [1.0] * 8
    overlap = read("router_overlap.json")
    assert overlap["patch_md5"] == checksum and overlap["source_sha256"] == captures["inputs"]["E"]
    assert [c["rows"] for c in overlap["cells"]] == [4096,8192,8624,16384]
    assert all(c["matching_outputs"] and all(c["combined_ms"][a]>0 for a in ("F","G")) for c in overlap["cells"])
    assert (evidence/"overlap_operations.csv").stat().st_size > 0
    replay = read("router_replay.json")
    assert replay["patch_md5"] == checksum and replay["source_sha256"] == captures["inputs"]["E"]
    assert [c["rows"] for c in replay["cases"]] == [4096,4097,8192,8624,16384]
    assert all(c["queued"] == 2000 and c["mixed_epoch_caught"] for c in replay["cases"])
    cost = read("router_cost.json")
    assert cost["patch_md5"] == checksum and cost["source_sha256"] == captures["inputs"]["E"]
    assert [c["rows"] for c in cost["cells"]] == [4096, 4097, 8192, 8624, 16384]
    for c in cost["cells"]:
        for arm in ("F", "G"):
            assert c["median_ms"][arm] > 0 and c["eager_peak_extra_bytes"][arm] > 0
            assert sum(s["arm"] == arm and s["ms"] > 0 for s in c["blocks"]) == 8
    assert "ROUTER_COST_PASS " + checksum in (evidence/"final-router-cost.log").read_text()
    traced = list(csv.DictReader((evidence/"router_kernels.csv").open()))
    assert all(sum(t["arm"] == arm and int(t["rows"]) == c["rows"] for t in traced) >= 3
               for c in cost["cells"] for arm in ("F","G"))
    for log, expected in {
        "d-mq.log": "MQ_CPU_PASS", "d-prepare.log": "DFLASH_PREPARE_PASS 126",
        "d-probs.log": "DFLASH_PROBS_PASS 150", "d-integration.log": "DFLASH_INTEGRATION_PASS 48 12 10 48 6",
        "d-upstream.log": "16 passed,", "d-topology.log": "57 passed,",
    }.items():
        assert expected in (evidence / log).read_text(), log
    assert read("d-integration.json")["verdict"] == "PASS"
    norm = read("norm_probe.json")
    assert norm["patch_md5"] == checksum and norm["tp"] == 8 and norm["width"] == 4096
    assert set(r["rows"] for r in norm["checks"]) == {4096, 4099, 4101, 8192, 16384}
    assert all(r["matched_bf16_elements"] == r["rows"] * norm["width"]
               and r["F_over_E_error_ratio"] <= 1.25 for r in norm["checks"])
    assert {r["tokens"] for r in norm["timings"]} == {4096, 8192, 16384}
    assert all(r["arms"][arm]["eager_kernel_trace"] for r in norm["timings"] for arm in ("E", "F"))
    assert "NORM_PROBE_PASS " + checksum in (evidence / "final-norm.log").read_text()
    rows = []
    for n in (4096, 8192, 16384):
        cells = [c for c in boundary["cells"] if c["T"] == n]
        assert {c["operator"] for c in cells} == {"attention", "ffn"} and len(cells) == 2
        assert all(c["shards_bit_equal_to_matching_full_rows"] == 8 for c in cells)
        times = {arm: sum(c["arms"][arm]["median_ms"] for c in cells) for arm in ("full", "shard")}
        rows.append(dict(tokens=n, B_ms=times["full"], E_ms=times["shard"],
                         saved_ms=times["full"]-times["shard"], device=boundary["device"]))
    with (evidence / "boundary_totals.csv").open("w") as w:
        out = csv.DictWriter(w, rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    (evidence / "tree.md5").write_text("".join(f"{d}  {path}\n" for path,d in sorted(pins["tree"].items())))
    print("G_STAGE1_PASS", checksum, f"{len(pins['tree'])} source files", "32 positive / 47 negative")
    for item in rows:
        print(item)


if __name__ == "__main__":
    main()
