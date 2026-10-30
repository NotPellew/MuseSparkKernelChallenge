"""Score-weighted columns (zz change 7): how many percent of the problem's score one microsecond of a row is worth.

Scoring rule (task files, not hand-entered): `problems/decode_layer/TASK.md:52` (the same paragraph in
`problems/attention_decode/TASK.md:50`, `problems/moe_w4a16/TASK.md:42`, `problems/prefill_layer/TASK.md:46`, root `TASK.md:60`
for bf16_proj): "A shape's weight is how many times one step runs it. A load's time is the sum of its shapes' times, each times
its weight. Your speedup on the problem is the geometric mean, over loads, of SGLang's load time over yours, so each load
counts equally."  The weights are the judge's own `case.weight` field of every benchmark in an okc profile JSON
(`profiles/<cand>.<job>.json`), which equals the TASK.md "load | shape | weight" table (decode_layer/TASK.md:37-50; unit test).

  S = ( prod_l  T_ref,l / L_l ) ** (1/N),   L_l = sum_s weight_s * time_s     (N = number of loads, 6 for decode)
  d ln S / d time_s = - weight_s / (N * L_l)        ->   one microsecond saved in shape s changes the score by
  delta_score_pct = 100 * weight_s / (N * L_l)      (first order, per us; "pct_per_us" below)
  load_pct_per_us = 100 * (sum_s weight_s) / (N * L_l)   = one us saved in EVERY shape of the load
  weighted gain   = gain_us * pct_per_us            (gain of the row's shape; a us-gain of a sliding-layer kernel is worth the
                                                     sliding weight; the same kernel's full-layer gain is a different row)
L_l uses the TIMES of the weights file (the board run's `median_ns`, the candidate's own time), so the factor is the marginal score
value at that operating point.  For another candidate's table (stack8d) the weights file is a board run of a nearby candidate; the
README/column note says which.
"""
import json
from pathlib import Path

from .roles import case_from_judge

SCORE_CITE = ("weights/formula: problems/decode_layer/TASK.md:37-52 (geometric mean over loads of sum_s weight_s*time_s); "
              "weights = case.weight of the judge profile JSON")


class ScoreModel:
    def __init__(self, shapes, source):
        self.shapes = shapes                 # key -> dict(load, weight, time_us)
        self.source = source
        self.loads = {}
        for v in shapes.values():
            self.loads.setdefault(v["load"], []).append(v)
        self.n_loads = len(self.loads)
        self.L_us = {ld: sum(v["weight"] * v["time_us"] for v in vs) for ld, vs in self.loads.items()}
        self.W = {ld: sum(v["weight"] for v in vs) for ld, vs in self.loads.items()}

    def factor(self, key):
        """-> dict(weight, load, L_load_us, n_loads, pct_per_us, load_pct_per_us) or None when the shape is not in the weights file"""
        v = self.shapes.get(key)
        if v is None:
            return None
        ld = v["load"]
        den = self.n_loads * self.L_us[ld]
        return dict(weight=v["weight"], load=ld, L_load_us=self.L_us[ld], n_loads=self.n_loads,
                    pct_per_us=100.0 * v["weight"] / den, load_pct_per_us=100.0 * self.W[ld] / den)


def read(path, problem, source=None, time_key="median_ns"):
    """Build a ScoreModel from an okc profile JSON (benchmarks[].case.weight / .load, benchmarks[].median_ns)."""
    from .inputs import sol_key
    d = json.loads(Path(path).read_text())
    shapes = {}
    for b in d["benchmarks"]:
        c = b["case"]
        if "weight" not in c or "load" not in c:
            raise ValueError(f"{path}: benchmark without case.weight / case.load: not a scored-shape profile")
        key = sol_key(case_from_judge(problem, c))
        shapes[key] = dict(load=c["load"], weight=float(c["weight"]), time_us=b[time_key] / 1e3)
    if not shapes:
        raise ValueError(f"{path}: no benchmarks")
    return ScoreModel(shapes, source or str(path))
