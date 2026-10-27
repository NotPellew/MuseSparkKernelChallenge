"""Exclusive in-layer A/B of cand_o12b_frozen.py against cand_o11a_cz_frozen.py (= the board row's file) on the 12
SCORED shapes at the judge's ctx 80000, prepared in ABAB order so node drift cancels.

Why (orchestrator, 2026-10-27 ~19:45 UTC): exact checks o11a 9112c3e6 1.8329x and o12 dff373ef 1.8136x ran on
different nodes. In absolute kernel time o12 is ~1.3 % faster (geomean); per shape it wins B32 / T256 verify by 5-7 %
but is 1.6-3.9 % slower at B1, and SGLang's baseline ran 2-7 % faster on o12's node. One paired run settles it;
h200_ab_o12b.py cannot (T128/T256 only, ctx 8192, where full-layer a9 does not engage).

Timing is local_check.graph_check(do_time=True): CUDA-graph replay of kernel_fn on a fresh input, CUPTI span per
replay, 256 MB L2 flush between replays, median of REPS. The two files are never prepared at the same time.
Score ratio = geomean over shapes of t(o12b) / t(o11a) (the baseline cancels shape by shape).

usage (repo root, exclusive lane): python3 problems/decode_layer/o15/h200_ab_scored.py
env: AB_ORDER (default "o12b,o11a,o12b,o11a"), AB_REPS (default 60), AB_SHAPES (first N scored shapes, smoke only)
"""
from __future__ import annotations

import gc
import math
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
sys.path.insert(0, LAYER)

import local_check as lc  # noqa: E402
import reference  # noqa: E402

FILES = {
    "o12b": os.path.join(LAYER, "cand_o12b_frozen.py"),
    "o11a": os.path.join(LAYER, "cand_o11a_cz_frozen.py"),
}
ORDER = os.environ.get("AB_ORDER", "o12b,o11a,o12b,o11a").split(",")
REPS = int(os.environ.get("AB_REPS", "60"))
SHAPES = lc.SCORED[: int(os.environ.get("AB_SHAPES", str(len(lc.SCORED))))]


def tag(text):
    c = lc.parse_case(text, 0)
    return f"B{c['batch']}{c['layer'][0]}{'v' if c.get('q_len', 1) > 1 else 'd'}"


def main():
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    times = {}  # (name, shape index) -> list of medians, one per round
    failed = False
    for rnd, name in enumerate(ORDER):
        mod = lc.load_module(FILES[name])
        t0 = time.time()
        state = mod.prepare({k: v.clone() for k, v in weights.items()})
        torch.cuda.synchronize()
        print(f"[ab] round {rnd} {name} prepare {time.time() - t0:.1f}s "
              f"mem {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
        for i, text in enumerate(SHAPES):
            case = lc.parse_case(text, 7100 + i)  # same seed for both files
            ok, msg, t = lc.graph_check(mod, state, case, weights, do_time=True, reps=REPS)
            rdy = state.get("ms", {}).get("rdy") if isinstance(state, dict) else None
            rdy_bad = int(rdy.abs().sum()) if torch.is_tensor(rdy) else 0
            if not ok or rdy_bad:
                failed = True
                print(f"[ab] FAIL round {rnd} {name} {tag(text)}: ok={ok} rdy={rdy_bad} {msg}", flush=True)
                continue
            t = t[0]  # _cupti_span_us returns (median us, replays)
            times.setdefault((name, i), []).append(t)
            print(f"[ab] round {rnd} {name} {tag(text):6s} {t:8.2f} us", flush=True)
        del state, mod
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    logs = []
    print("[ab] shape   o12b us   o11a us   ratio  (per-round o12b | o11a)", flush=True)
    for i, text in enumerate(SHAPES):
        a, b = times.get(("o12b", i)), times.get(("o11a", i))
        if not a or not b:
            failed = True
            print(f"[ab] {tag(text)} ratio unavailable", flush=True)
            continue
        ma, mb = statistics.median(a), statistics.median(b)
        logs.append(math.log(ma / mb))
        print(f"[ab] {tag(text):6s} {ma:9.2f} {mb:9.2f} {ma / mb:7.4f}  ({' '.join(f'{x:.1f}' for x in a)} | "
              f"{' '.join(f'{x:.1f}' for x in b)})", flush=True)
    if logs:
        g = math.exp(sum(logs) / len(logs))
        print(f"[ab] GEOMEAN t(o12b)/t(o11a) = {g:.4f} over {len(logs)} shapes -> o12b score x{1 / g:.4f} vs o11a",
              flush=True)
    print("[ab] SOME FAILED" if failed else "[ab] ALL MEASURED", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
