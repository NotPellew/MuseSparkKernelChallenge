#!/usr/bin/env python3
"""Option 3 re-check on STANDALONE c1b: the base arm of finx (box job opus-holes-finx) dumps per-CTA A / B done (median of
the replays, OKC_DEBUG stamp build) and the routing per case. Standalone c1b's route() puts fat chunks first (bcut.jobs_of
fat_first=True, source l.824-849); the cut math is bcut.ranges (VERIFIED on decode 0415). Same fits as bcut.py.
  .venv-judge/bin/python problems/moe_w4a16/holes/bcut_c1b.py [finx.json]   -> results/bcut_c1b.json"""
import json
import os
import statistics
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bcut  # noqa: E402


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "finx.json")
    d = json.load(open(path))
    out = {}
    for case in d["cases"]:
        if case.get("arm") != "base" or "cta_B_done" not in case:
            continue
        ids = torch.tensor(case["ids"])
        jc = bcut.jobs_of(ids, fat_first=True)
        rA, rB = bcut.ranges(jc, 0), bcut.ranges(jc, 1)
        G = len(rA)
        A, B = case["cta_A_done"], case["cta_B_done"]
        cs = [c for c in range(G) if A[c] is not None and B[c] is not None]
        am, bm = statistics.median(A[c] for c in cs), statistics.median(B[c] for c in cs)
        geo = {c: (bcut.geometry(jc, *rA[c], 0), bcut.geometry(jc, *rB[c], 1)) for c in cs}
        y = [B[c] - bm for c in cs]
        ar = [A[c] - am for c in cs]
        fits = {
            "A_end only": bcut.ols([ar], y),
            "B geometry only": bcut.ols([[geo[c][1]["lead"] > 0 for c in cs], [geo[c][1]["trail"] > 0 for c in cs],
                                         [geo[c][1]["lead"] for c in cs], [geo[c][1]["trail"] for c in cs], [geo[c][1]["cost"] for c in cs]], y),
            "A_end + B geometry": bcut.ols([ar, [geo[c][1]["lead"] > 0 for c in cs], [geo[c][1]["trail"] > 0 for c in cs],
                                            [geo[c][1]["lead"] for c in cs], [geo[c][1]["trail"] for c in cs], [geo[c][1]["cost"] for c in cs]], y),
            "A geometry -> A_end": bcut.ols([[geo[c][0]["lead"] > 0 for c in cs], [geo[c][0]["trail"] > 0 for c in cs],
                                             [geo[c][0]["lead"] for c in cs], [geo[c][0]["trail"] for c in cs], [geo[c][0]["cost"] for c in cs]], ar),
        }
        r = {"bs": case["bs"], "seed": case["seedtag"], "jobs": len(jc), "n": len(cs),
             "B_spread_max_minus_med": round(max(y), 2), "A_spread_max_minus_med": round(max(ar), 2),
             "R2": {k: round(v[1], 3) for k, v in fits.items()}}
        for k in ("B geometry only", "A_end + B geometry"):
            res = np.asarray(y) - fits[k][2]
            r["B_spread_left_" + k] = round(float(res.max() - np.median(res)), 2)
        for ph, val, med_, gi in (("A", A, am, 0), ("B", B, bm, 1)):
            cls = [c for c in cs if 7 <= geo[c][gi]["lead"] <= 13 and geo[c][gi]["trail"] >= 9]
            oth = [c for c in cs if c not in cls]
            if cls and oth:
                r[f"29c_class_{ph}"] = {"n": len(cls), "class": round(statistics.mean(val[c] - med_ for c in cls), 2),
                                       "rest": round(statistics.mean(val[c] - med_ for c in oth), 2)}
        out[f"bs{case['bs']}.{case['seedtag']}"] = r
        print(json.dumps(r), flush=True)
    json.dump(out, open(os.path.join(HERE, "results", "bcut_c1b.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
