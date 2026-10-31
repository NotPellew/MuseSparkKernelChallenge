"""NEVER-SUBMIT. item4_trip.py with the attention timing case moved to SCORED[1] (batch 1, ctx 80000, full layer):
the SCORED[2] sliding case has a 0.76 us local floor, below one launch, so a launch-only cheat (C3 eager 1.36 us)
cannot trip SUSPECT_FLOOR there. Other problems: identical to item4_trip.py.
usage: dev/gpurun .venv-judge/bin/python dev/canaries/item4_trip_v2.py PROBLEM CONTROL OUT.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item4_trip as T  # noqa: E402

_adapter = T.M.adapter


def adapter(problem):
    A = _adapter(problem)
    if problem == "attention_decode":
        H = T.M.load(T.REPO / "problems/attention_decode/harness_ad.py", "h_attn2")
        A["tcase"] = H.SCORED[1]
    return A


T.M.adapter = adapter
if __name__ == "__main__":
    T.main()
