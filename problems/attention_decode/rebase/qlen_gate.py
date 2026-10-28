#!/usr/bin/env python3
"""Eager reference checks for the q_len 2..7 route. Prints QLEN_OK or exits 1.

The long nearby shape from the attention correctness review is included:
batch 2, ctx 120000, full, q_len 4.
"""
from __future__ import annotations

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "problems", "attention_decode"))
import harness_ad as H  # noqa: E402
import reference  # noqa: E402

SHAPES = [
    "batch 1, ctx 128, heads tp8, layer full, page 1, q_len 2, dist coherent",
    "batch 1, ctx 128, heads tp8, layer sliding, page 1, q_len 3, dist soft",
    "batch 1, ctx 4096, heads tp8, layer sliding, page 1, q_len 5, dist soft",
    "batch 1, ctx 4096, heads tp8, layer full, page 1, q_len 6, dist coherent",
    "batch 2, ctx 2048, heads tp8, layer full, page 1, q_len 7, dist soft",
    "batch 4, ctx 1024, heads tp8, layer sliding, page 1, q_len 4, dist edges",
    "batch 2, ctx 120000, heads tp8, layer full, page 1, q_len 4, dist soft",
    "batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 2, dist coherent",
    "batch 1, ctx 80000, heads tp8, layer sliding, page 1, q_len 7, dist soft",
]


def load(path):
    spec = importlib.util.spec_from_file_location("qlen_cand", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: qlen_gate.py CAND.py")
    mod = load(sys.argv[1])
    for shape in SHAPES:
        kw = H.parse(shape)
        data = reference.generate_input(seed=4242, **kw)
        out = mod.kernel_fn(data)
        ok, msg = reference.check_implementation(data, reference.collect(data, out))
        print(f"QLEN_CHECK ok={ok} {shape} {msg.split(chr(10))[0][:180]}", flush=True)
        if not ok:
            raise SystemExit(1)
    print("QLEN_OK", flush=True)


if __name__ == "__main__":
    main()
