"""Runs a small set of shapes (one per kernel instance / launch variant) through MuseAttention, each checked against the
reference, for compute-sanitizer. Use tests/run_sanitizer.sh (memcheck / synccheck / racecheck, two racecheck builds)."""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]  # tests/ (common) and the package root (muse_attn)

import sys

import torch

import common as C
import muse_attn

SHAPES = [
    # wv9 cfg 0 (BN64 OVL static): sliding verify s8 (merge_t<8>), s4 (merge_t<4>), full verify B1 s132 (wv_merge, 85 empty splits)
    "batch 16, ctx 3000, heads tp8, layer sliding, page 1, q_len 8, spread agentic, dist soft",
    "batch 32, ctx 300, heads tp8, layer sliding, page 1, q_len 8, spread mixed, dist soft",
    "batch 1, ctx 3000, heads tp8, layer full, page 1, q_len 8, dist soft",
    # wv9 cfg 1 (BN128 SYNC static + wv_merge): B3 s42 page 64 mixed
    "batch 3, ctx 4000, heads tp8, layer full, page 64, q_len 6, spread mixed, dist soft",
    # wv9 cfg 2 (TU + merge_tu): T < G (122 empty CTAs), mixed page 16 kv 1/64 q_len 7, B32 tiny contexts
    "batch 5, ctx 100, heads tp8, layer full, page 1, q_len 8, dist soft",
    "batch 12, ctx 700, heads tp8, layer full, page 16, q_len 7, spread mixed, dist soft, kv_scale 0.015625",
    "batch 32, ctx 150, heads tp8, layer full, page 1, q_len 4, spread mixed, dist edges",
    # wv (r4): sliding verify B1 (33 splits, FUSE prologue)
    "batch 1, ctx 2100, heads tp8, layer sliding, page 1, q_len 8, dist edges",
    # sl: sliding decode (push) and verify (8 warps); full decode B1 with several clusters (sl_merge)
    "batch 16, ctx 5000, heads tp8, layer sliding, page 1, spread agentic, dist soft",
    "batch 6, ctx 3000, heads tp8, layer sliding, page 1, q_len 6, dist soft",
    "batch 1, ctx 66500, heads tp8, layer full, page 1, dist soft",
    # c1: full decode
    "batch 4, ctx 3000, heads tp8, layer full, page 1, dist soft",
]

att = muse_attn.MuseAttention(fallback=C.reference_fallback)
bad = 0
for shape in (sys.argv[1:] or SHAPES):
    data = C.make(shape, 11)
    out = att(data)
    torch.cuda.synchronize()
    ok, msg = C.check(data, out)
    bad += not ok
    print("PASS" if ok else "FAIL", muse_attn.route_label(att.route_for(data)), shape, msg, flush=True)
sys.exit(1 if bad else 0)
