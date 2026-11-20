"""Exercise the sealed scorer with synthetic clocks, timings and Nsight rows."""

import json
import sqlite3
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import release

PACKET = release.BOX.parent / "h200"
P4 = release.ROOT / "dev/research/timing_table/tools/p4_validity.py"
sys.path.insert(0, str(PACKET))
import score  # noqa: E402


def parity_log(root, replay_count=2000):
    lines = []
    for fmt in ("lut", "prmt", "sc6"):
        for t in sorted({*score.SHAPES, 384, 385}):
            for mode in ("G-repeat", "eager", "replay"):
                item = {"case": f"{fmt}/{t}/{mode}", "differing_bf16_values": 0}
                if mode == "replay":
                    item["replays_checked"] = (
                        replay_count if t in score.SOAK_WIDTHS else 5
                    )
                lines.append(json.dumps(item))
    (root / "parity.log").write_text("\n".join([*lines, "G_CHUNK_PARITY PASS"]) + "\n")


def fake_arms(root):
    samples = []
    start = 1_800_000_000_000_000_000
    (root / "p4-profile.csv").touch()
    for arm, path in score.PATHS.items():
        for stem in (
            f"warm-{arm}",
            f"profile-{arm}",
            *(f"time-{i}-{arm}" for i in range(score.BLOCKS)),
        ):
            (root / f"{stem}.log").write_text(f"[path] {arm} {path}\n")
            records = {}
            for case, t in score.CASES.items():
                calls = score.calls_per_graph(case)
                nrow = min(t * calls, 8)
                count = min(t * calls, 32)
                record = dict(
                    digest=case,
                    calls_per_graph=calls,
                    unique_experts=count,
                    local_routes=t * calls,
                )
                if stem.startswith("warm"):
                    record.update(rows=[[0.5] * 4096] * nrow, weight=[0.5] * nrow)
                else:
                    record["clock_ns"] = [start, start + 700_000_000]
                    if stem.startswith("time"):
                        record["us"] = [2 if arm.startswith("wgs") else 3] * 9
                        for offset in range(1, 7):
                            stamp = datetime.fromtimestamp(
                                start / 1e9 + offset / 10, timezone.utc
                            )
                            samples.append(
                                (case, stamp.strftime("%Y/%m/%d %H:%M:%S.%f"))
                            )
                    start += 1_000_000_000
                records[case] = record
            score.write_json(
                root / f"{stem}.json", {"arm": arm, "path": path, "shapes": records}
            )
        with sqlite3.connect(root / f"profile-{arm}.sqlite") as conn:
            conn.executescript("""
                CREATE TABLE StringIds(id, value);
                CREATE TABLE NVTX_EVENTS(start,end,text,textId);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,streamId,demangledName);
            """)
            conn.execute(
                "INSERT INTO StringIds VALUES(1,?)",
                (f"void {score.KERNELS[arm]}<fixture>(x)",),
            )
            for i, (case, t) in enumerate(score.CASES.items(), 1):
                begin = 100000 * i
                conn.execute(
                    "INSERT INTO NVTX_EVENTS VALUES(?,?,?,NULL)",
                    (begin, begin + 10000, f"shape:{case}"),
                )
                launches = 3 * score.calls_per_graph(case)
                count = launches * ((t + 383) // 384 if arm.startswith("wgs") else 2)
                conn.executemany(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,1,1)",
                    (
                        (begin + 30 * j, begin + 30 * j + 20)
                        for j in range(1, count + 1)
                    ),
                )
    return samples


def clocks(root, samples, flagged):
    (root / "p4-clean.csv").write_text(
        "".join(
            f"{stamp}, 1830 MHz, 3201 MHz, 0x{4 if case in flagged else 0:x}, 250 W, 40 %\n"
            for case, stamp in samples
        )
    )


def call(root, *, clean=False, failure=None):
    args = ["--clean"] if clean else []
    result = subprocess.run(
        [sys.executable, "-B", PACKET / "score.py", *args, root, P4],
        capture_output=True,
        text=True,
        check=False,
    )
    if failure is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1 and failure in result.stderr, result.stderr


def main(root):
    parity_log(root)
    samples = fake_arms(root)
    clocks(root, samples, {"8192"})
    repeat_path = root / "time-1-wgs-aa.json"
    saved = json.loads(repeat_path.read_text())
    mutated = json.loads(repeat_path.read_text())
    mutated["shapes"]["32"]["us"] = [2.25] * 9
    score.write_json(repeat_path, mutated)
    call(root, clean=True)
    preliminary = json.loads((root / "timing-clean.json").read_text())
    assert (
        preliminary[0]["marlin_relative_to_wgs"]["verdict"]
        == "PROFILE_PATH_GATE_PENDING"
    )
    assert not (root / "timing.json").exists()
    call(root)
    table = {row["case"]: row for row in json.loads((root / "timing.json").read_text())}
    for t in score.SHAPES:
        case = str(t)
        working_set = min(t * score.calls_per_graph(case), 32) * score.EXPERT_BYTES
        assert working_set >= 4 * 62_914_560, (case, working_set)
    assert table["1"]["calls_per_graph"] == 10
    assert table["8"]["calls_per_graph"] == 2
    assert table["1"]["humming_relative_to_wgs"]["verdict"] == "WGS_FASTER"
    assert table["8192"]["marlin_relative_to_wgs"]["verdict"] == "EXCLUDED_CLOCKS"
    assert table["8192"]["clean_clock"]["slowdown_samples"]["sw_power_cap"] > 0
    assert table["16384"]["marlin_relative_to_wgs"]["verdict"] == "WGS_FASTER"
    assert table["32"]["eligibility"] == "EXCLUDED_AA"
    assert sum(row["eligibility"] == "CLEAN" for row in table.values()) == 7
    assert len(list(root.glob("lanes-*.svg"))) == 36
    print(
        "one flagged shape and one A/A miss excluded, 7 clean cases retained and 36 trace lanes: 0"
    )
    profile = json.loads((root / "profile-wgs.json").read_text())
    ts = profile["shapes"]["16384"]["clock_ns"][0] + 100_000_000
    stamp = datetime.fromtimestamp(ts / 1e9, timezone.utc).strftime(
        "%Y/%m/%d %H:%M:%S.%f"
    )
    (root / "p4-profile.csv").write_text(
        f"{stamp}, 1830 MHz, 3201 MHz, 0x20, 250 W, 40 %\n"
    )
    call(root)
    table = {row["case"]: row for row in json.loads((root / "timing.json").read_text())}
    assert table["16384"]["eligibility"] == "EXCLUDED_CLOCKS"
    assert table["16384"]["profile_clock"]["slowdown_samples"] == {"sw_thermal": 1}
    assert table["1"]["eligibility"] == "CLEAN"
    print("one profiled thermal sample excluded only its own shape: 0")
    score.write_json(repeat_path, saved)
    clocks(root, samples, score.CASES)
    call(root, clean=True)
    call(root, failure="no clean comparable shape")
    print("all shapes flagged rejected: 1")
    (root / "profile-humming.log").write_text("[path] humming marlin\n")
    call(root, failure="profile-humming")
    print("wrong profiled path rejected: 1")
    parity_log(root, replay_count=1999)
    call(root, clean=True, failure="missing or invalid G parity comparison")
    print("short replay receipt rejected: 1")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="pr4a-score-") as directory:
        main(Path(directory))
