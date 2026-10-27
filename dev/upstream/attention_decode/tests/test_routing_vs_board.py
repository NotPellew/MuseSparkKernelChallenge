"""CPU-only: muse_attn.routing.choose_route reproduces the board file's `_choice` on a dense grid of shapes.

The board file (problems/attention_decode/cand_r10_frozen_e.py) is imported with CUDA hidden (its import-time build is skipped)
and its module state is faked into the "judge view": sm_90a, FA3 present, every build served, SL geometry always usable. The
grid covers the scored shapes, every batch size 1..64 around the routing thresholds (4 / 8 / 15 / 16 / 24 / 32 / 40 / 41),
q_len 1..8, pages 1 / 3 / 16 / 64, windows 0 / 2048 / 4096 (+8192 informational), tp8 and dp heads, and page-table capacities around the span
guard (0.8-1.25 x 2048 / 83,000). Known, documented differences: dp heads and shapes the table does not cover go to the
`fa3` fall-back here, to the board's Triton K1 / FA3-hybrid code there.

  OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python dev/upstream/attention_decode/tests/test_routing_vs_board.py
"""
from __future__ import annotations

import importlib.util
import itertools
import os
import sys

sys.dont_write_bytecode = True  # never write .pyc files into problems/

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # the board's import-time _init() returns at once without a device

import torch  # noqa: E402

PROBLEM = os.path.join(HERE, "..", "..", "..", "..", "problems", "attention_decode")
spec = importlib.util.spec_from_file_location("board_r10e", os.path.join(PROBLEM, "cand_r10_frozen_e.py"))
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)

# ---- judge view
torch.cuda.is_available = lambda: True
torch.cuda.get_device_capability = lambda *a, **k: (9, 0)
b._HAS_FA3 = True


class _Mod:
    def wv9_cfgs(self):
        return [64 | (6 << 8) | (2 << 12) | (1 << 16), 128 | (4 << 8) | (2 << 12), 128 | (4 << 8) | (2 << 12) | (1 << 16) | (32 << 20)]


b._WV9["mod"] = b._M2["mod"] = _Mod()
b._sl_usable = lambda cfg, pt_shape, sc: b._sl_ok(cfg)
b._c1_module = lambda: object()
b._wv_module = lambda: object()
b._wv8_module = lambda: object()

from muse_attn import routing as R  # noqa: E402

WV9CFG = {(64, 6, 2, 1, 0): 0, (128, 4, 2, 0, 0): 1, (128, 4, 2, 1, 32): 2}


def board_route(cfg, max_tok):
    kind, p = b._choice(cfg, (cfg["batch"], max_tok // cfg["page_size"]))
    if kind == "sl":
        p = tuple(p)
        return R.SL(*(p + (8, 1, 0)[len(p) - 2:]))  # (ns, pad[, nw[, ncl[, push]]]) with the board's defaults
    if kind == "c1":
        return R.C1(p[0], p[2])
    if kind == "wv":
        return R.WV(p[0])
    if kind == "wv9":
        return R.WV9(p[0], WV9CFG[tuple(p[1])])
    return R.FA3()  # hyb / h128 / k1: not ours


def cfg_of(batch, length, window, page, heads):
    hq, hkv = (16, 2) if heads == "tp8" else (128, 16)
    return dict(batch=batch, q_len=length, num_q_heads=hq, num_kv_heads=hkv, head_dim=64, page_size=page, window=window,
                rope_theta=500000.0 if window else 0.0, qk_scale_factor=5.4730064863875, sm_scale=0.125, kv_scale=1.0)


batches = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 20, 23, 24, 25, 28, 31, 32, 33, 36, 39, 40, 41, 48, 64]
lens = [1, 2, 4, 5, 7, 8]
windows = [0, 2048, 4096, 8192]
pages = [1, 3, 16, 64]
toks = [10, 500, 1700, 2048, 2600, 3000, 5000, 20000, 62000, 66392, 80001, 86009, 96000, 103742, 107500, 150000, 1048576]
n = diff = skipped_dp = info8192 = 0
shown = 0
for batch, length, window, page, tok in itertools.product(batches, lens, windows, pages, toks):
    for heads in ("tp8", "dp"):
        cfg = cfg_of(batch, length, window, page, heads)
        max_tok = max(page, tok // page * page)
        mine = R.choose_route(cfg, max_tok)
        theirs = board_route(cfg, max_tok)
        n += 1
        if heads == "dp":  # board: Triton K1 / hybrid, here: fa3 fall-back (documented difference); both must be non-ours
            skipped_dp += 1
            assert isinstance(mine, R.FA3) and isinstance(theirs, R.FA3), (cfg, mine, theirs)
            continue
        if mine != theirs and window > 4096:
            info8192 += 1  # outside every supported window (kernels validated for <= 4096; Muse uses 2048): informational
            continue
        if mine != theirs:
            diff += 1
            if shown < 25:
                shown += 1
                print("DIFF", dict(B=batch, L=length, window=window, page=page, max_tok=max_tok), "mine", mine, "board", theirs)
print(f"{n} (shape, heads) combinations, {skipped_dp} dp (both fall back); {diff} differences in the tp8 routes "
      f"(windows 0 / 2048 / 4096); {info8192} informational differences at window 8192 (unsupported; the board's table lookup "
      f"ignores the window value and its dp/else rules differ)")
sys.exit(1 if diff else 0)
