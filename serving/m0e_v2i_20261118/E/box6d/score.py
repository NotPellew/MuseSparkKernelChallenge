"""Recompute the layer comparison from the mandatory E/B captures and, when completed, stock."""
import json
import math
from pathlib import Path
import sys

from arm import N, path_gate, shape_gate
from hardware import platform, p4
from layers import compare
from setup import box, require
from stage_weights import digest
import cache_entries
import stage_receipt
import stock_budget
from trace import analyze
from window import window

ORDER = ["trace-E", "trace-B", "trace-stock"]


def read(path):
    return json.loads(path.read_bytes())


def check_trial(rec, log, arm, seed, prompts, lower, wall_start, wall_end):
    require(rec["seed"] == seed and rec["prompt_sha256"] == prompts[str(seed)], "prompt identity")
    require((rec["first_count"], rec["prompt"], rec["cached"], rec["completion"]) == (1, N, 0, 1),
            "request result")
    begin, end = rec["log_span"]
    require(lower <= begin < end <= len(log), "request log frame")
    chunks = shape_gate(log[begin:end].decode(errors="replace"), arm)
    require([list(v) for v in chunks] == rec["chunks"], "chunk log mismatch")
    require(math.isfinite(rec["e2e_s"]) and 0 < rec["ttft_s"] <= rec["e2e_s"], "client latency")
    a, b = rec["utc_ns"]
    require(wall_start <= a < b < wall_end and abs((b-a)/1e9 - rec["ttft_s"]) < .01, "client wall clocks")
    return end, b


def check_stop(raw, control, seal):
    release = read(raw/"release.json")
    require(release == read(control/"release.json") and release["packet_md5"] == seal,
            "controller, guest or packet identity differs")
    window(release, release["start_request_epoch"])
    start = release["start_request_epoch"]
    owned = read(control/"owned.json")
    unit = owned["unit"]
    probe = read(control/"stop-probe.json")
    dispatch = stock_budget.stamp(control/"start.dispatched")
    require(probe["instance_id"] == release["instance_id"] and probe["state"] == "STOPPED"
            and 0 < probe["epoch"] <= start and (control/"fuse.intent").read_text().strip() == unit
            and (control/"fuse.txt").read_text().strip() == f"FUSE_VERIFIED unit={unit} fuse={release['stop_fuse_epoch']}"
            and stock_budget.stamp(control/"start.claimed") == start
            and start <= dispatch <= start+2 and dispatch <= stock_budget.stamp(raw/"trace-E/BEGIN"),
            "missing PC fuse, identity probe or single-start dispatch evidence")
    stop = read(control/"stop.json")
    confirmed = stop["stopped_confirmed_epoch"]
    require(stop["state"] == "STOPPED" and stop["instance_id"] == release["instance_id"]
            and start == stop["start_request_epoch"] and stop["deadline_epoch"] == release["deadline_epoch"]
            and type(confirmed) is int and start <= stock_budget.stamp(raw/"BODY_COMPLETE") <= confirmed <= release["deadline_epoch"] and stop["seal"] == seal,
            "unconfirmed stop or exceeded billing window")
    cleanup = read(control/"cleanup.json")
    ids = owned["ids"]
    deleted = cleanup["deleted_confirmed_epoch"]
    require(set(ids) == {"instance", "boot_disk", "data_disk", "pricing_policy"} and
            len(set(ids.values())) == 4 and all(isinstance(i, str) and i for i in ids.values())
            and ids["instance"] == release["instance_id"] == cleanup["instance_id"]
            and cleanup["absent"] == ids and cleanup["seal"] == seal
            and cleanup["stopped_confirmed_epoch"] == confirmed and cleanup["fuse_disarmed_before_delete"] is True
            and cleanup["cleanup_deadline_epoch"] == confirmed + 300
            and type(deleted) is int and confirmed <= deleted <= confirmed + 300, "disposal receipt")
    return {"node_seconds_upper_bound": confirmed-start, "deleted_confirmed_epoch": deleted,
            "usd_gpu_compute_upper_bound": (confirmed-start)*8*float(release["provider_max_usd_per_gpu_hour"])/3600}


def trace_sides(raw):
    """Validate optional-arm admission before authorizing any offline export."""
    receipt = read(raw/"release.json")
    window(receipt, receipt["start_request_epoch"])
    row = read(raw/"stock.json")
    status = stock_budget.validate(raw, receipt["body_end_epoch"], row)
    attempted = ORDER if row["attempted"] else ORDER[:2]
    require((raw/"order.txt").read_text().splitlines() == attempted, "arm order")
    require({p.name for p in raw.iterdir() if p.name.startswith(("trace-", "warm-"))} == set(attempted),
            "unexpected or missing arm directories")
    return (ORDER if status == "COMPLETE" else ORDER[:2]), status


def evaluate(raw, output):
    from cold_evidence import validate as validate_cold
    completed, stock_status = trace_sides(raw)
    receipt = read(raw/"release.json")
    require(read(raw/"stock.json")["end_epoch"] <= stock_budget.stamp(raw/"BODY_COMPLETE") <= receipt["body_end_epoch"],
            "guest body completion outside the approved window")
    require(validate_cold(read(raw/"cold.json"), receipt) <= stock_budget.stamp(raw/"trace-E"/"BEGIN"),
            "E started before cold preparation completed")
    stage_receipt.validate(read(raw/"weights.json"))
    changes = cache_entries.changes(raw, (raw/"order.txt").read_text().splitlines(),
                                   read(box/"cache-inventory.json")["binary_sha256"])
    clock = platform(raw)
    require(list(clock) == list(map(int, (raw/"clock.txt").read_text().split())), "clock readback")
    installed = read(box/"installed.json")
    prompts = read(box/"prompts.sha256.json")
    layers, phases = {}, {}
    for entry in completed:
        side = entry.removeprefix("trace-")
        folder = raw/entry
        require(not (folder/"ARM_ERROR").exists(), entry+" observed failure")
        rec = read(folder/"arm.json")
        require(rec["arm"] == side and rec["mode"] == "trace" and read(folder/"sources.json") == installed[side],
                entry+" source")
        log = (folder/"server.log").read_bytes()
        path_gate(log.decode(errors="replace"), side)
        # Guest stamps are integer seconds. Include only the final fractional second of READY.
        start_ns = stock_budget.stamp(folder/"BEGIN") * 10**9
        end_ns = min(stock_budget.stamp(folder/"READY")+1, receipt["body_end_epoch"]) * 10**9
        end, last_ns = check_trial(rec["warm"], log, side, 5300, prompts, 0, start_ns, end_ns)
        trial, = rec["trials"]
        end, last_ns = check_trial(trial, log, side, 6201, prompts, end, last_ns, end_ns)
        p4(folder/"p4-6201.csv", clock, trial["utc_ns"])
        require((folder/"capture.sha256").read_text().split() == [digest(folder/"request.nsys-rep"), "request.nsys-rep"],
                "raw report fingerprint")
        dest = output/entry
        phase, marks = analyze(dest/"request.sqlite", dest, side)
        require(abs(phase["ms"]-1000*trial["ttft_s"]) < max(10,10*trial["ttft_s"]), "client vs NVTX interval")
        phases[side] = dict(client_ms=1000*trial["ttft_s"], **phase)
        layers[side] = marks
        if side == "E":
            require(rec["replay_status"] == "COMPLETE" and len(rec["replay"]) == 2, "mandatory E replay")
            for i, replay in enumerate(rec["replay"]):
                end, last_ns = check_trial(replay, log, side, 6202+i, prompts, end, last_ns, end_ns)
                require(replay["e2e_s"] <= 20, "E replay exceeded timeout")
        else:
            require(rec["replay_status"] == "NOT_SCHEDULED" and not rec["replay"], "unexpected replay")
    report = compare(layers["B"], layers["E"])
    return dict(report, E_short_replay="COMPLETE", stock_status=stock_status, phase=phases, cache_changes=changes)


if __name__ == "__main__":
    if sys.argv[1] == "--arms":
        raw, control = map(Path, sys.argv[2:4])
        check_stop(raw, control, sys.argv[4])
        print(" ".join(trace_sides(raw)[0]))
    else:
        raw, out, control = map(Path, sys.argv[1:4])
        cost = check_stop(raw, control, sys.argv[4])
        result = evaluate(raw, out)
        result["provider"] = cost
        with (out/"decision.json").open("x") as fp:
            json.dump(result, fp, indent=2)
        print("M0E6B DIAGNOSTIC", result["verdict"], "B/E", result["B_over_E"],
              "E short replay", result["E_short_replay"], "stock", result["stock_status"])
