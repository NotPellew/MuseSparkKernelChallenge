"""Output identity of the package vs the board file's kernels (problems/moe_w4a16/cand_r18_fb.py, judge run 388ba81ab5f941aa).

The board module is imported and prepared exactly as the judge does (prepare(weights): repack, build, self-tests) on the same
weights; then, per shape, both implementations run on identical copies of the same input.
  1. the repacked weights (codes, scales, tensor scales, sf_fast) are tensor-equal to the board's;
  2. when both take the same kernel pair (always, on a card whose shared memory fits the table; locally the board's own
     shared-memory substitution picks fallback3, the package's picks PORTABLE = the same kernels) the outputs must be BIT-IDENTICAL
     (the SASS of every kernel is identical, tools/ + README 6; the host plumbing is the only thing under test here).
  A shape on which the two take different kernels is reported (and compared by relative L2), never silently skipped.

usage: dev/gpurun .venv-judge/bin/python -I dev/upstream/moe_w4a16/tests/test_identity.py [--set scored|boundary|all] [--seed 777]
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]

import torch

import common as C
from muse_moe import MuseMoE, build, dispatch

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="all", choices=["scored", "boundary", "all"])
ap.add_argument("--seed", type=int, default=777)
args = ap.parse_args()

t0 = time.time()
w = C.local_weights()
mw = C.moe_weights(w)
moe = MuseMoE(mw)
assert moe.ext is not None, build.info()

spec = importlib.util.spec_from_file_location("board_r18_fb", C.BOARD)
board = importlib.util.module_from_spec(spec)
spec.loader.exec_module(board)
board.VERBOSE = False
st = board.prepare(w)
assert st["mode"] == "fused", f"the board file did not take its fused path here: {st['mode']}"
print(f"[env] {torch.cuda.get_device_name()}  package: {build.info()}  board prepare done ({time.time() - t0:.0f}s)", flush=True)

bad = 0
# 1. repack identity
for name in ("w13_q", "w13_s", "w13_gs", "w2_q", "w2_s", "w2_gs"):
    a, b = getattr(mw, name), st[name]
    same = a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    bad += not same
    print(f"repack {name:7s} {tuple(a.shape)} {a.dtype}: {'bit-identical to the board' if same else 'DIFFERENT'}", flush=True)
same = mw.sf_fast == st["sf_fast"] and mw.w13_nrb == st["w13_nrb"] and mw.w2_nrb == st["w2_nrb"] \
    and torch.equal(mw.norm_w, st["norm_w"])
bad += not same
print(f"sf_fast / nrb / norm_w: {'identical' if same else 'DIFFERENT'}", flush=True)

variants = C.ext_variants()


def board_plan(bs):
    """(K1, K2) names the board's _fused launches for a chunk of bs tokens on THIS card."""
    ch = board._pick(st, bs)
    v1, v2 = ch[0], ch[2]
    if not (board._smem_ok(v1, bs) and board._smem_ok(v2, bs)):
        v1, v2 = st["fallback3"][0], st["fallback3"][2]
    return C.board_name(board.VARIANTS[v1], variants), C.board_name(board.VARIANTS[v2], variants)


shapes = []
if args.set in ("scored", "all"):
    shapes += [(bs, d) for bs, d in C.TESTS + C.SCORED]
if args.set in ("boundary", "all"):
    shapes += [(bs, d) for bs in C.BOUNDARY for d in ("normal", "skewed")]
    shapes += [(bs, d) for d in ("hot1", "hot4", "all8", "sparse1", "nolocal", "dup") for bs in (1, 8, 33, 129, 257)]
seen, n_same, n_ident, n_diff = set(), 0, 0, 0
for bs, dist in shapes:
    if (bs, dist) in seen:
        continue
    seen.add((bs, dist))
    d = C.make_input(bs, dist, args.seed + bs)
    d_b = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
    out_b = board.kernel_fn(d_b, st)
    out_o = moe(d["hidden_states"], d["topk_ids"], d["topk_weights"])
    torch.cuda.synchronize()
    chunk = min(bs, dispatch.BS_CHUNK)
    nb, no = board_plan(chunk), (moe.plan(chunk).k1, moe.plan(chunk).k2)
    ident = out_b.shape == out_o.shape and torch.equal(out_b.view(torch.int16), out_o.view(torch.int16))
    if nb == no:
        n_same += 1
        n_ident += ident
        bad += not ident
        print(f"{'IDENT' if ident else 'DIFF!'}  bs {bs:5d} {dist:8s} {no[0]} + {no[1]}", flush=True)
    else:
        n_diff += 1
        rel = float((out_b.float() - out_o.float()).norm() / out_b.float().norm().clamp(min=1e-12))
        print(f"other  bs {bs:5d} {dist:8s} board {nb} vs package {no}: rel L2 {rel:.2e}", flush=True)
print(f"\nrepack identity + {n_ident}/{n_same} same-kernel shapes bit-identical; {n_diff} shapes on different kernels  ({time.time() - t0:.0f}s)")
print("test_identity:", "PASS" if not bad else f"FAIL ({bad})")
sys.exit(1 if bad else 0)
