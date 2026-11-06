#!/usr/bin/env python3
"""LOCAL REHEARSAL 2 only (lives in tests/out/, never in the sealed packet; Yannic's GO 2026-11-06): may an arm whose
REAL gate failed still continue? Exit 0 only if the gate's findings are exactly one finding, the rehearsal's own
launcher-wrapper finding for this arm, string for string, as box/stage2b_score.py words it:
    ["server", "<arm>: launcher <wrapper path> <wrapper md5> is not the pinned launch_tiny.sh"]
Anything else exits 1 and the rehearsal stops as production would: another finding, a second finding, another arm,
another launcher path or md5, or a missing or unreadable gate record.
  python3 -I tolerant_gate.py --gate <D2B>/<arm>.gate.json --arm ARM --launcher PATH --md5 MD5"""
import argparse
import json
import sys


def expected(arm: str, launcher: str, md5: str) -> list:
    return ["server", f"{arm}: launcher {launcher} {md5} is not the pinned launch_tiny.sh"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--launcher", required=True)
    ap.add_argument("--md5", required=True)
    a = ap.parse_args(argv)
    try:
        rec = json.load(open(a.gate))
    except (OSError, ValueError) as exc:
        print(f"NOT TOLERATED: no readable gate record ({type(exc).__name__})")
        return 1
    want = [expected(a.arm, a.launcher, a.md5)]
    got = rec.get("findings")
    if rec.get("arm") == a.arm and got == want:
        print(f"TOLERATED (rehearsal launcher wrapper only): {want[0][1]}")
        return 0
    print(f"NOT TOLERATED: {len(got) if isinstance(got, list) else got} finding(s): {got}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
