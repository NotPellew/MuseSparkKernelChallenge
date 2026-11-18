"""Exercise the C profiler reader on both retained physical B traces as the control arm."""
import csv
import json
import os
import sqlite3
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

PACKET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKET / "box"))
import timeline

parent = PACKET.parents[2] / "h200/results/m0eb2_20261118_measure"
with tempfile.TemporaryDirectory(dir=os.environ["DEV_JOB_SCRATCH"]) as temp:
    work = Path(temp)
    (work / "clock.json").write_bytes((parent / "clock.json").read_bytes())
    for size in (8192, 16384):
        old, tag = f"trace-B-{size}", f"trace-A-{size}"
        source = json.loads((parent / f"{old}.json").read_bytes())
        assert source["patch"] == "8f97133774f5acf97cd6e2a034392291"
        # The earlier trial predates the probe's SM-count field. The trial ran
        # on the 132-SM H200. Preserve its timings and real kernel signatures.
        source["sm_count"] = 132
        (work / f"{tag}.json").write_text(json.dumps(source))
        with sqlite3.connect(f"{(parent / (old + '.sqlite')).as_uri()}?mode=ro&immutable=1", uri=True) as original:
            with sqlite3.connect(work / f"{tag}.sqlite") as copy:
                original.backup(copy)
                changed = copy.execute("UPDATE NVTX_EVENTS SET text = replace(text, 'BTRACE B ', 'BTRACE A ')"
                                       " WHERE text LIKE 'BTRACE B %'").rowcount
                assert changed == 12
        timeline.profile(work, tag, "A", size)
        with (parent / f"{old}-ops.csv").open() as previous, (work / f"{tag}-ops.csv").open() as current:
            totals = defaultdict(float)
            rows = 0
            fields = ("cell", "mode", "rep", "stream", "name", "start_us", "us", "pre_gap_us", "post_gap_us")
            for a, b in zip(csv.DictReader(previous), csv.DictReader(current), strict=True):
                assert all(a[k] == b[k] for k in fields)
                if "grouped_projection" in b["name"]:
                    expected = float(b["padded_floor_us"])
                    leaf = int(b["leaf"])
                    assert (expected > 0) == (leaf == 0)
                    totals[b["cell"], b["mode"], b["rep"]] += expected
                rows += 1
        assert len(totals) == 12
        for (key, _, _), measured in totals.items():
            counts = source["cells"][key]["counts"]
            padded = sum((n + 63) // 64 * 64 for n in counts)
            expected = padded * 6 * 4096**2 / (132 * 4096 * 1320)
            assert abs(measured - expected) < 1e-8
        print(f"{size} preserved {rows} device activities and waits, verified 12 full-call padded floors")
print("PARENT_TRACE_REPLAY_PASS")
