#!/usr/bin/env python3
"""XP3 v2 clock validity (P4) for ONE timing process: explicit 1830 / 3201 MHz targets, the process's own window markers, logger
liveness and coverage. Replaces reading the whole-job smi file with a min==max rule (v1). CPU only.

  python3 xp3v2_p4.py SMI_CSV WINDOW_JSON [--json OUT]

SMI_CSV = `nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,power.draw,utilization.gpu
            --format=csv,noheader -lms 100` started BEFORE the process and stopped AFTER it. WINDOW_JSON = {start_epoch, end_epoch}
written by the process around its GPU-active region (allocations .. last post-check, or the whole profiled pass).
VALID needs, inside the window: >= P4_MIN_BUSY busy samples (util > 0); every busy sample at exactly SM 1830 MHz and memory 3201 MHz;
no slowdown bit in any busy sample; the log must start at or before the window start, end at or after the window end, and have no
gap longer than P4_MAX_GAP_S across the window; every non-blank log line must parse. Anything else is INVALID / INSUFFICIENT
(both are evidence failures)."""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xp3v2_spec as S  # noqa: E402

TS = re.compile(r"^(\d{4})/(\d{2})/(\d{2}) (\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?$")


def parse_ts(s: str):
    m = TS.match(s.strip())
    if not m:
        return None
    y, mo, d, h, mi, se = (int(m.group(i)) for i in range(1, 7))
    frac = float("0." + m.group(7)) if m.group(7) else 0.0
    return time.mktime((y, mo, d, h, mi, se, 0, 0, -1)) + frac


def parse_log(path):
    rows, bad = [], 0
    for line in Path(path).read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        p = [x.strip() for x in line.split(",")]
        try:
            if len(p) != 6:
                raise ValueError("fields")
            t = parse_ts(p[0])
            if t is None or not p[1].endswith("MHz") or not p[2].endswith("MHz") or not p[3].lower().startswith("0x") \
                    or not p[5].endswith("%"):
                raise ValueError("format")
            rows.append({"t": t, "sm": float(p[1].split()[0]), "mem": float(p[2].split()[0]), "bits": int(p[3], 16),
                         "util": float(p[5].split()[0])})
        except (ValueError, IndexError):
            bad += 1
    rows.sort(key=lambda r: r["t"])
    return rows, bad


def check(smi_csv, window_json) -> dict:
    out = {"smi_csv": str(smi_csv), "window_json": str(window_json), "verdict": "INVALID", "reasons": []}
    why = out["reasons"]
    try:
        w = json.loads(Path(window_json).read_text())
        t0, t1 = float(w["start_epoch"]), float(w["end_epoch"])
        if not (t1 > t0):
            raise ValueError("empty window")
    except Exception as e:  # noqa: BLE001
        why.append(f"window marker missing/invalid: {type(e).__name__}: {e}")
        return out
    try:
        rows, bad = parse_log(smi_csv)
    except OSError as e:
        why.append(f"smi log unreadable: {e}")
        return out
    out.update(window_s=round(t1 - t0, 3), n_log=len(rows), n_unparsable=bad)
    if bad:
        why.append(f"{bad} unparsable non-blank log line(s)")
    if not rows:
        why.append("no samples")
        return out
    if rows[0]["t"] > t0:
        why.append(f"logger started {rows[0]['t'] - t0:.3f} s after the window start (no coverage)")
    if rows[-1]["t"] < t1:
        why.append(f"logger ended {t1 - rows[-1]['t']:.3f} s before the window end (no coverage / died)")
    span = [r for r in rows if t0 - S.P4_MAX_GAP_S <= r["t"] <= t1 + S.P4_MAX_GAP_S]
    pre = [r for r in rows if r["t"] <= t0]
    post = [r for r in rows if r["t"] >= t1]
    if pre and post:
        chain = ([pre[-1]] + [r for r in rows if t0 < r["t"] < t1] + [post[0]])
        gap = max(b["t"] - a["t"] for a, b in zip(chain, chain[1:]))
        out["max_gap_s"] = round(gap, 3)
        if gap > S.P4_MAX_GAP_S:
            why.append(f"logger gap {gap:.3f} s > {S.P4_MAX_GAP_S} s inside the window (liveness)")
    inside = [r for r in rows if t0 <= r["t"] <= t1]
    busy = [r for r in inside if r["util"] > 0]
    out.update(n_window=len(inside), n_busy=len(busy), n_span=len(span))
    if len(busy) < S.P4_MIN_BUSY:
        out["verdict"] = "INSUFFICIENT"
        why.append(f"{len(busy)} busy samples in the window (< {S.P4_MIN_BUSY})")
    else:
        sms = sorted({r["sm"] for r in busy})
        mems = sorted({r["mem"] for r in busy})
        out.update(sm_values=sms, mem_values=mems)
        if sms != [float(S.CLOCK_SM_MHZ)]:
            why.append(f"busy SM clocks {sms} != exactly [{S.CLOCK_SM_MHZ}] MHz")
        if mems != [float(S.CLOCK_MEM_MHZ)]:
            why.append(f"busy memory clocks {mems} != exactly [{S.CLOCK_MEM_MHZ}] MHz")
        slow = sum(1 for r in busy if r["bits"] & S.SLOWDOWN_MASK)
        out["n_slowdown_busy"] = slow
        if slow:
            why.append(f"{slow}/{len(busy)} busy samples carry a slowdown bit")
    if not why:
        out["verdict"] = "VALID"
    elif out["verdict"] != "INSUFFICIENT":
        out["verdict"] = "INVALID"
    return out


def main():
    res = check(sys.argv[1], sys.argv[2])
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(res, indent=1, sort_keys=True))
    print(f"P4 {res['verdict']} busy={res.get('n_busy')} window={res.get('window_s')}s {'; '.join(res['reasons'])}")
    sys.exit(0 if res["verdict"] == "VALID" else 3)


if __name__ == "__main__":
    main()
