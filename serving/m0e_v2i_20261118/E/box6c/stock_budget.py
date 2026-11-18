"""Admit stock only if both complete required arms leave a measured time margin."""
import json
import math
from pathlib import Path
import sys
import time

from setup import require


def read(path):
    return json.loads(path.read_bytes())


def stamp(path):
    return int(path.read_text().strip())


def threshold(seconds):
    require(len(seconds) == 2 and all(type(t) is int and t > 0 for t in seconds), "E/B durations")
    return max(240, math.ceil(max(seconds) * 1.4)) + 45


def required_times(folder, body):
    release = read(folder / "release.json")["start_request_epoch"]
    times = []
    previous = release
    for side in ("trace-E", "trace-B"):
        begin, ready = (stamp(folder / side / key) for key in ("BEGIN", "READY"))
        require(previous <= begin < ready <= body, f"{side} begin/ready outside body or out of order")
        times.append(ready - begin)
        previous = ready
    return times, previous


def validate(folder, body, row):
    seconds, last_ready = required_times(folder, body)
    need = threshold(seconds)
    when, end, cut = (row[k] for k in ("decision_epoch", "end_epoch", "cutoff_epoch"))
    require(type(when) is int and type(end) is int and last_ready <= when <= end <= body and cut == body - 45,
            "stock timestamps")
    require(when - last_ready <= 10, "delayed stock admission")
    require(row["required_arm_seconds"] == seconds and type(row["attempted"]) is bool,
            "stock duration basis")
    side = folder / "trace-stock"
    if not row["attempted"]:
        require(row["status"] == "SKIPPED_BUDGET" and body - when < need and row["timeout_rc"] is None
                and not side.exists(), "skipped stock with available budget or contradictory evidence")
        return row["status"]
    require(body - when >= need and when <= stamp(side / "BEGIN") < cut, "stock admission")
    require(not (side / "ARM_ERROR").exists(), "observed stock failure")
    if row["status"] == "SKIPPED_BUDGET":
        event = read(side / "budget-stop.json")
        require(row["timeout_rc"] == 124 and cut <= event["observed_epoch"] <= end <= body
                and event["observed_running"] is True and not (side / "READY").exists(), "stock timeout evidence")
    else:
        require(row["status"] == "COMPLETE" and row["timeout_rc"] == 0
                and stamp(side / "BEGIN") < stamp(side / "READY") <= end and not (side / "budget-stop.json").exists(),
                "stock completion evidence")
    return row["status"]


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    body = int(sys.argv[2])
    times, _ = required_times(folder, body)
    now = int(time.time())
    if sys.argv[3] == "admit":
        print(now if body - now >= threshold(times) else -now)
    else:
        when = int(sys.argv[4])
        rc = int(sys.argv[5]) if when > 0 else None
        row = dict(status="COMPLETE" if rc == 0 else "SKIPPED_BUDGET", decision_epoch=abs(when),
                   attempted=when > 0, cutoff_epoch=body - 45, end_epoch=now, timeout_rc=rc,
                   required_arm_seconds=times)
        validate(folder, body, row)
        with (folder / "stock.json").open("x") as fp:
            json.dump(row, fp, indent=2)
