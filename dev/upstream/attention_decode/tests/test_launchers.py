"""Launcher parameters OUTSIDE the routed set: every family's entry point is run with split counts / chunks / cluster sizes the
route table never picks, on small shapes, and checked against the reference (and, for wv9 and wv, the merge selection:
merge_t<4>/<8> up to 8 static splits, wv_merge above, merge_tu for the token-uniform split). Proves the launchers are general,
not just correct at the routed configurations.

  dev/gpurun .venv-judge/bin/python dev/upstream/attention_decode/tests/test_launchers.py
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import torch  # noqa: E402

import common as C  # noqa: E402
import muse_attn  # noqa: E402
from muse_attn import ops, routing  # noqa: E402

att = muse_attn.MuseAttention(fallback=False)
ext, st = att.ext, att.state
FULL_V = "batch {b}, ctx {c}, heads tp8, layer full, page {p}, q_len {l}, spread {s}, dist soft"
SLID_V = "batch {b}, ctx {c}, heads tp8, layer sliding, page {p}, q_len {l}, spread {s}, dist soft"
FULL_D = "batch {b}, ctx {c}, heads tp8, layer full, page {p}, spread {s}, dist soft"
SLID_D = "batch {b}, ctx {c}, heads tp8, layer sliding, page {p}, spread {s}, dist soft"
cases = []
# wv9: static splits across the merge thresholds (1, 3, 4, 5, 8 -> merge_t; 9, 12, 16, 17, 192 -> wv_merge), all three configs
for cfg in (0, 1):
    for ns in (1, 3, 4, 5, 8, 9, 12, 16, 17, 64, 192):
        cases.append(("wv9", FULL_V.format(b=3, c=3000, p=1, l=8, s="mixed"), routing.WV9(ns, cfg)))
cases.append(("wv9", SLID_V.format(b=5, c=4000, p=16, l=5, s="mixed"), routing.WV9(6, 0)))
# wv9 token-uniform: G smaller / larger than the tile count, G = 1, B = 1 and B = 32 (the segment-table limit)
for g in (1, 2, 7, 64, 132, 192):
    cases.append(("wv9", FULL_V.format(b=6, c=900, p=1, l=7, s="mixed"), routing.WV9(g, 2)))
cases.append(("wv9", FULL_V.format(b=32, c=300, p=1, l=8, s="mixed"), routing.WV9(132, 2)))
cases.append(("wv9", FULL_V.format(b=1, c=5000, p=64, l=2, s="fixed"), routing.WV9(132, 2)))
# wv (r4): splits and a full-layer window
for ns in (1, 2, 5, 33, 192):
    cases.append(("wv", SLID_V.format(b=2, c=3000, p=1, l=8, s="mixed"), routing.WV(ns)))
cases.append(("wv", FULL_V.format(b=2, c=3000, p=16, l=6, s="mixed"), routing.WV(7)))
# c1: chunk / group sizes (one and two merge levels), sliding and full, pages
for chunk, gs in ((128, 4), (256, 2), (1024, 16), (5120, 32), (100000, 16)):
    cases.append(("c1", FULL_D.format(b=3, c=20000, p=1, s="mixed"), routing.C1(chunk, gs)))
cases.append(("c1", SLID_D.format(b=4, c=6000, p=64, s="agentic"), routing.C1(256, 8)))
# sl: cluster sizes 1..8, full layer with several clusters (sl_merge), push on/off, verify 8 and 16 warps
for ns in (1, 2, 3, 4, 8):
    cases.append(("sl", SLID_D.format(b=3, c=5000, p=1, s="mixed"), routing.SL(ns, 0)))
for ns in (4, 6, 8):
    cases.append(("sl", SLID_V.format(b=4, c=5000, p=16, l=8, s="mixed"), routing.SL(ns, 0)))
cases.append(("sl", SLID_V.format(b=4, c=5000, p=1, l=8, s="mixed"), routing.SL(8, 0, 16)))
cases.append(("sl", SLID_D.format(b=5, c=4000, p=1, s="mixed"), routing.SL(4, 0, 8, 1, 1)))
for ns, ncl, ctx in ((8, 2, 2500), (2, 5, 2500), (2, 40, 20000)):
    cases.append(("sl", FULL_D.format(b=2, c=ctx, p=1, s="mixed"), routing.SL(ns, 0, 8, ncl)))
cases.append(("sl", FULL_V.format(b=2, c=3000, p=1, l=8, s="mixed"), routing.SL(4, 0, 8, 3)))

RUN = {"wv9": ops.verify_wv9, "wv": ops.verify_wv_b1, "c1": ops.decode_c1, "sl": ops.sliding_sl}
bad = skipped = 0
for fam, shape, route in cases:
    data = C.make(shape, 21)
    try:
        if fam == "sl" and ops.sl_geometry(ext, st, data["config"], data["page_table"].shape[1] * data["config"]["page_size"], route) is None:
            print("SKIP", f"{muse_attn.route_label(route):26s}", f"[{shape}]", "(tiles do not fit shared memory on this card)", flush=True)
            skipped += 1
            continue
        out = RUN[fam](ext, st, data, route)
        torch.cuda.synchronize()
        ok, msg = C.check(data, out)
    except Exception as e:  # noqa: BLE001
        ok, msg = False, f"{type(e).__name__}: {str(e)[:160]}"
    bad += not ok
    print("PASS" if ok else "FAIL", f"{muse_attn.route_label(route):26s}", f"[{shape}]", msg[:90], flush=True)
    del data
print(f"{len(cases) - bad - skipped}/{len(cases) - skipped} launcher configurations pass ({skipped} skipped: do not fit this card)")
sys.exit(1 if bad else 0)
