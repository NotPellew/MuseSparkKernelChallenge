#!/usr/bin/env python3
"""Short compute-sanitizer launches for the frozen prefill rebase. Does not edit the candidate.

  compute-sanitizer --tool synccheck --print-limit 40 \\
    python3 problems/prefill_layer/rebase/vj_sync.py problems/prefill_layer/rebase/cand_vj_base.py
  python3 problems/prefill_layer/rebase/vj_sync.py --sync-log /tmp/prefill_sync.log

A divergent barrier fails the classifier. The frozen file stays unmodified either way.
"""
from __future__ import annotations

import os
import pathlib
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.dirname(HERE)
sys.path.insert(0, PROB)
import dev_harness as H  # noqa: E402
import reference  # noqa: E402

# Default: sliding q_len 300, full q_len 753, and the full page-64 outliers test.
# SYNC_PAGE64=small replaces that last case. The full outliers launch did not
# finish under synccheck in 45 minutes (job 0211). The small case still executes
# pos/page and pos%page, and the q_len 128 sliding case runs fused MoE rel_sync.
def cases():
    if os.environ.get("SYNC_PAGE64") == "small":
        return [
            dict(batch=1, ctx=256, layer="full", q_len=64, dist="outliers", page=64),
            dict(batch=1, ctx=0, layer="sliding", q_len=128, page=1),
        ]
    return [H.TESTS[0], H.TESTS[1], H.TESTS[3]]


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
    summaries = [ln.strip() for ln in text.splitlines() if "ERROR SUMMARY" in ln]
    print("SYNC_SUMMARIES " + " | ".join(summaries[-6:]), flush=True)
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
    mod = H.load_module(sys.argv[1])
    # The cuBLASLt sweep times every heuristic under the sanitizer. That is not a named barrier.
    # kernel_fn then uses torch.mm for those dense GEMMs. Attention and MoE kernels still run.
    def _skip_tune(st):
        print("SYNC_TUNE_SKIPPED", flush=True)
        return {}
    mod._tune_lt = _skip_tune

    def _skip_validate(st, variants):
        # prepare()'s validator launches FlashAttention. That library's own barrier
        # (FlashAttnFwdSm90 +0xc670) aborts synccheck before our kernels run.
        print("SYNC_ATTN_VALIDATE_SKIPPED", flush=True)
        return set(mod.ATTN_FIXED.values())

    mod._validate_attn = _skip_validate
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    print(f"SYNC_ATTN_CHOICE {state.get('attn_choice')}", flush=True)
    torch.cuda.synchronize()
    print("SYNC_PREPARE_DONE", flush=True)
    for i, case in enumerate(cases()):
        print(f"SYNC_SHAPE {i} {case}", flush=True)
        data = H.make_case(case, weights, seed=3100 + i)
        out = mod.kernel_fn(data, state)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, reference.collect(data, out), weights)
        print(f"SYNC_DONE {i} ok={ok} {msg.split(chr(10))[0][:180]}", flush=True)
        if not ok:
            raise SystemExit(2)
    print("SYNC_LAUNCHES_DONE", flush=True)


if __name__ == "__main__":
    main()
