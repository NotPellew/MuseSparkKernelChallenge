"""Output identity of the cleaned package vs the board file's kernels (problems/attention_decode/cand_r10_frozen_e.py,
scored run 89cbcc512f12446b / check 5ac71a49).

Per shape both implementations run on identical copies of the same input. When both take the same kernel family (c1 / sl /
wv / wv9) with the same split configuration, the sources are the same code (tools/sass_compare.py: byte-identical SASS on
sm_90a; the same text in the sm_120 emulation build used here) and the output and the new cache rows must be BIT-IDENTICAL.
When the routes differ (the board falls back to its own Triton / FA3 hybrids; locally FA3 is absent so it uses C1 / K1
verify kernels), the two outputs are compared with each other (relative L2) and only reported: correctness against the
reference is test_correctness.py's job.

usage: dev/gpurun .venv-judge/bin/python -I dev/upstream/attention_decode/tests/test_identity.py [--set scored|routes|all]
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]  # tests/ (common) and the package root (muse_attn)

import argparse
import importlib.util
import os
import sys
import time

import torch

import common as C
import muse_attn

ap = argparse.ArgumentParser()
ap.add_argument("--board", default=os.path.join(C.PROBLEM, "cand_r10_frozen_e.py"))
ap.add_argument("--set", default="all", choices=["scored", "routes", "all"])
ap.add_argument("--shape", action="append", default=[])
ap.add_argument("--seed", type=int, default=777)
args = ap.parse_args()

spec = importlib.util.spec_from_file_location("board_r10e", args.board)
board = importlib.util.module_from_spec(spec)
spec.loader.exec_module(board)  # builds the board's kernels (its own import-time _init)

shapes = list(args.shape) or {"scored": C.SCORED, "routes": C.ROUTES, "all": C.SCORED + C.ROUTES}[args.set]
att = muse_attn.MuseAttention(fallback=C.reference_fallback)
FAMILY = {"c1": "c1", "sl": "sl", "wv": "wv", "wv9": "wv9"}
n_same = n_ident = n_diff = 0
bad = []
for shape in shapes:
    t0 = time.time()
    data = C.make(shape, args.seed)
    cfg = data["config"]
    if cfg["num_q_heads"] != 16:  # dp heads: not our kernels
        continue
    bchoice = board._choice(cfg, data["page_table"].shape)
    bfam = FAMILY.get(bchoice[0], "other")
    route = att.route_for(data)
    ofam = muse_attn.route_label(route).split("/")[0]
    d_board, d_ours = data, C.clone(data)
    out_b = board.kernel_fn(d_board)
    out_o = att(d_ours)
    torch.cuda.synchronize()
    slots = data["cache_loc"].long()
    hkv = cfg["num_kv_heads"]
    same_cache = all(torch.equal(d_board[k].view(-1, hkv * 64).view(torch.uint8)[slots],
                                 d_ours[k].view(-1, hkv * 64).view(torch.uint8)[slots]) for k in ("k_cache", "v_cache"))
    ident = torch.equal(out_b, out_o) and same_cache
    rel = float((out_b.float() - out_o.float()).norm() / out_b.float().norm().clamp(min=1e-12))
    same_code = bfam == ofam and bfam != "other"
    if same_code:
        n_same += 1
        n_ident += ident
        if not ident:
            bad.append(shape)
    else:
        n_diff += 1
    print(f"{'IDENTICAL' if ident else 'DIFFER   '} {'same-kernel' if same_code else 'other-path '} board={board._fmt(bchoice):28s} "
          f"ours={muse_attn.route_label(route):30s} rel_l2={rel:.2e} {time.time() - t0:5.1f}s [{shape}]", flush=True)
    del data, d_board, d_ours, out_b, out_o
    torch.cuda.empty_cache()
print(f"same-kernel shapes: {n_ident}/{n_same} bit-identical (output and new K/V rows); other-path shapes: {n_diff}")
if bad:
    print("NOT identical although the kernel family matches:", *bad, sep="\n  ")
sys.exit(1 if bad else 0)
