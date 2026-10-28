#!/usr/bin/env python3
"""Numeric or changing-input soak of one prefill candidate.

Uses the same cases as vj_bigcheck.py. A pass is MEASURED for these cases only.

  python3 -u problems/prefill_layer/rebase/vj_gate_h2.py numeric PATH LABEL
  python3 -u problems/prefill_layer/rebase/vj_gate_h2.py soak PATH LABEL
"""
from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vj_bigcheck as G  # noqa: E402


def numeric(path, label):
    weights = G.reference.generate_weights(G.reference.WEIGHTS_SEED)
    mod = G.prepare(path, label, weights)
    bad = 0
    for name, case in G.NUMERIC:
        case = {**case, "name": name}
        try:
            ok = G.run_one(mod, label, case, weights, 4242)
        except Exception as exc:
            ok = False
            print(f"NUM {label} {name} EXC {type(exc).__name__}: {exc}", flush=True)
        if not ok:
            bad += 1
        torch.cuda.empty_cache()
    print(f"NUMERIC_FAILS {bad}", flush=True)
    return bad


def soak(path, label):
    weights = G.reference.generate_weights(G.reference.WEIGHTS_SEED)
    mod = G.prepare(path, label, weights)
    bad = 0
    for case in G.SOAK:
        for seed in G.SOAK_SEEDS:
            try:
                ok = G.run_one(mod, label, case, weights, seed)
            except Exception as exc:
                ok = False
                print(f"NUM {label} soak seed={seed} EXC {type(exc).__name__}: {exc}", flush=True)
            if not ok:
                bad += 1
        torch.cuda.empty_cache()
    print(f"SOAK_FAILS {bad}", flush=True)
    return bad


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("numeric", "soak"):
        raise SystemExit("usage: vj_gate_h2.py numeric|soak PATH LABEL")
    path = sys.argv[2]
    if not os.path.isfile(path):
        raise SystemExit(f"missing {path}")
    fails = numeric(path, sys.argv[3]) if sys.argv[1] == "numeric" else soak(path, sys.argv[3])
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
