#!/usr/bin/env python3
"""Print cand/base from a judge_replica --vs JSON.

The JSON speedup is incumbent/candidate. sglang_us is the incumbent (--vs file)
and ours_us is the candidate. A shape counts only when status is pass and
candidate/incumbent <= 0.97.
"""
import json
import sys
from pathlib import Path

BAR = 0.97


def main() -> int:
    path = Path(sys.argv[1])
    if not path.exists():
        print(f"no json {path}")
        return 1
    data = json.loads(path.read_text())
    per = data.get("per_shape") or {}
    detail = {s.get("label"): s for s in data.get("shapes_detail") or []}
    print(f"status {data.get('status')} shapes {len(per)}")
    counted = 0
    for lab, row in per.items():
        ours = row.get("ours_us")
        base = row.get("sglang_us")
        status = row.get("status")
        ratio = None if ours is None or not base else ours / base
        win = ratio is not None and ratio <= BAR and status == "pass"
        counted += int(win)
        ratio_s = "na" if ratio is None else f"{ratio:.4f}"
        print(
            f"{'COUNT' if win else 'no':5} ratio {ratio_s:>8} "
            f"cand_us {ours} base_us {base} speedup {row.get('speedup')} "
            f"{status} {lab}"
        )
        kerns = (detail.get(lab) or {}).get("kernels") or []
        if kerns:
            name = kerns[0][0] if isinstance(kerns[0], (list, tuple)) else kerns[0]
            print(f"      kernel {name}")
    print(f"counted {counted} of {len(per)} at ratio <= {BAR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
