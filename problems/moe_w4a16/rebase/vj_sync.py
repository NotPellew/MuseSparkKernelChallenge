#!/usr/bin/env python3
"""compute-sanitizer launches for a standalone MoE candidate.

  compute-sanitizer --tool synccheck --print-limit 40 --kernel-name regex=moe_fused \
    python3 -u problems/moe_w4a16/rebase/vj_sync.py problems/moe_w4a16/rebase/cand_vj_hard5.py
  python3 -u problems/moe_w4a16/rebase/vj_sync.py --sync-log /tmp/moe_hard5_sync.log
"""
from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.dirname(HERE)
sys.path.insert(0, PROB)
import reference  # noqa: E402

SHAPES = [(1, "normal"), (8, "normal"), (16, "normal"), (32, "normal"), (128, "normal"), (256, "normal")]


def load(path):
    spec = importlib.util.spec_from_file_location("moe_sync_cand", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def classify_sync(path):
    text = pathlib.Path(path).read_text(errors="replace")
    print(text[-6000:], flush=True)
    bad = []
    low = text.lower()
    if "illegal memory access" in low or "misaligned address" in low:
        bad.append("illegal")
    if "divergent thread" in low:
        bad.append("divergent")
    for line in text.splitlines():
        if "SYNC_DONE" in line and "ok=False" in line:
            bad.append(line.strip()[:180])
    if "SYNC_LAUNCHES_DONE" not in text:
        bad.append("missing SYNC_LAUNCHES_DONE")
    import re

    summaries = [ln.strip() for ln in text.splitlines() if "ERROR SUMMARY" in ln]
    print("SYNC_SUMMARIES " + " | ".join(summaries[-8:]), flush=True)
    counts = [int(m.group(1)) for ln in summaries if (m := re.search(r"ERROR SUMMARY:\s*(\d+)", ln))]
    if not counts:
        bad.append("no ERROR SUMMARY")
    elif any(n != 0 for n in counts):
        bad.append("error summary " + ",".join(str(n) for n in counts if n))
    if bad:
        print("SYNC_NEW " + "; ".join(bad), flush=True)
        raise SystemExit(1)
    print("SYNC_CLEAN", flush=True)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--sync-log":
        classify_sync(sys.argv[2])
        return
    if len(sys.argv) != 2:
        raise SystemExit("usage: vj_sync.py CAND.py | vj_sync.py --sync-log LOG")
    mod = load(sys.argv[1])
    dev = "cuda"
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device=dev)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    if any(k in state for k in ("fb_w13", "fb_w2", "fb_norm")):
        raise SystemExit("prepare stored dequantized FP32 weights")
    print("SYNC_PREPARE_DONE", flush=True)
    for rep in range(2):
        for bs, dist in SHAPES:
            data = reference.generate_input(bs, "ep8", seed=4242 + bs + 17 * rep, dist=dist, device=dev)
            out = mod.kernel_fn(data, state)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, out, weights)
            print(f"SYNC_DONE rep={rep} bs={bs} ok={ok} {str(msg).split(chr(10))[0][:160]}", flush=True)
            if not ok:
                raise SystemExit(2)
    print("SYNC_LAUNCHES_DONE", flush=True)


if __name__ == "__main__":
    main()
