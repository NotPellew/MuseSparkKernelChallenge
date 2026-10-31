#!/usr/bin/env python3
"""DESCRIPTIVE localisation of the window C K=30 rate test (prereg v1 'FAIL: no submit; localize (which case, which side)').
Not gate evidence; the verdict stays the scorer's (RATETEST FAIL). Per case: the OLD modal router row (pooled OLD, as the
scorer), then per side the count of calls whose row != OLD modal, and every distinct row with its per-side counts.
  .venv-judge/bin/python -I dev/research/windowC_results_2026-10-31/k30_localize.py h200/results/s10_skew_k30/pt
"""
import sys, hashlib
from collections import Counter
from pathlib import Path
import torch

NEW = ["s10on", "s10off", "s10def"]; OLD = ["s9on", "s9off", "s8d", "s8doff"]; AA = "s9onB"
CASES = ["S8", "S9", "U9", "S16", "U16", "S16F"]


def main(pt):
    pt = Path(pt)
    global AA
    sides_extra = [AA] if (pt / f"{AA}__S8.pt").exists() else []   # window B's K=5 data has no A/A side
    for cs in CASES:
        calls = {}
        for s in NEW + OLD + sides_extra:
            d = torch.load(pt / f"{s}__{cs}.pt", map_location="cpu", weights_only=False)
            assert not (d.get("error") or d.get("trap")), (s, cs)
            calls[s] = d["eager"]  # the scorer's input (graph calls are descriptive only, not read here)
        row = lambda c: c["rids"].contiguous().numpy().tobytes() + c["rwts"].contiguous().view(torch.int32).numpy().tobytes()
        h = lambda r: hashlib.md5(r).hexdigest()[:7]
        old_rows = Counter(row(c) for s in OLD for c in calls[s])
        mo = old_rows.most_common(1)[0][0]
        print(f"== {cs}: OLD modal row {h(mo)} ({old_rows[mo]}/{sum(old_rows.values())} OLD calls)")
        print("   alt (!= OLD modal) per side: " + "  ".join(f"{s} {sum(row(c) != mo for c in calls[s])}/{len(calls[s])}" for s in NEW + OLD + sides_extra))
        allrows = Counter(row(c) for s in NEW + OLD + sides_extra for c in calls[s])
        for r, n in allrows.most_common():
            per = {s: sum(row(c) == r for c in calls[s]) for s in NEW + OLD + sides_extra}
            print(f"   row {h(r)} total {n:3d}: " + " ".join(f"{s}={v}" for s, v in per.items() if v))
        # per-side call order: alternate positions (first 30 calls) for the NEW sides
        for s in NEW:
            seq = "".join("x" if row(c) != mo else "." for c in calls[s])
            print(f"   {s:7s} seq {seq}")


if __name__ == "__main__":
    main(sys.argv[1])
