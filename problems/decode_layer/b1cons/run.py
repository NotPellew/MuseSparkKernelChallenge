#!/usr/bin/env python3
"""Removed-ideal ceiling for _boundary1. Whole-graph CUDA medians, cold L2, 20 reps.

  python3 problems/decode_layer/b1cons/run.py spans {base,rm}
  python3 problems/decode_layer/b1cons/run.py merge

T=1 and T=8 only, sliding and full. rm skips _boundary1; its outputs are wrong.
local_start is 0. Ceiling is base - rm (microseconds K4 costs inside the graph).
"""
from __future__ import annotations

import importlib.util
import statistics
import sys
import pathlib

import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "problems" / "decode_layer"))
import reference  # noqa: E402

RES = HERE / "results"
ARMS = {
    "base": ROOT / "problems/decode_layer/gemm_largeT/cand_gld_hw2.py",
    "rm": HERE / "v_rm.py",
}
SPAN_SHAPES = []
for _layer in ("sliding", "full"):
    for _batch, _q_len in ((1, 1), (1, 8)):
        SPAN_SHAPES.append(dict(
            batch=_batch, ctx=80000, layer=_layer, q_len=_q_len, seed=1000 + _batch * 10 + _q_len,
            page=1, dist="soft", spread="fixed", local_start=0,
        ))


def load_module(path: pathlib.Path):
    spec = importlib.util.spec_from_file_location("b1rm_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_data(case):
    return reference.generate_input(
        **{k: v for k, v in case.items() if k != "local_start"},
        local_start=0,
    )


def _cupti_span_us(g, flush, reps: int):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            flush.neg_()
            g.replay()
        torch.cuda.synchronize()
    evs = sorted(
        (e for e in prof.profiler.kineto_results.events()
         if e.device_type() == torch.autograd.DeviceType.CUDA and e.duration_ns() > 0),
        key=lambda e: e.start_ns(),
    )
    spans, cur = [], None
    for e in evs:
        if "neg_kernel" in e.name():
            if cur:
                spans.append(cur[1] - cur[0])
            cur = None
        else:
            s0, s1 = e.start_ns(), e.start_ns() + e.duration_ns()
            cur = (s0, s1) if cur is None else (min(cur[0], s0), max(cur[1], s1))
    if cur:
        spans.append(cur[1] - cur[0])
    if len(spans) < reps // 2:
        raise RuntimeError(f"only {len(spans)} spans from {reps} replays")
    return statistics.median(spans) / 1e3, len(spans)


def spans(arm: str) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    mod = load_module(ARMS[arm])
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    print(f"prepare {arm}", flush=True)
    state = mod.prepare(weights)
    flush = torch.empty(256 * 2**20 // 4, device="cuda")
    rows = []
    for case in SPAN_SHAPES:
        tokens = case["batch"] * case["q_len"]
        data = make_data(case)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod.kernel_fn(data, state)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            mod.kernel_fn(data, state)
        for _ in range(2):
            g.replay()
        torch.cuda.synchronize()
        us, n = _cupti_span_us(g, flush, 20)
        if us > 1_000_000:
            raise SystemExit(f"FAIL span {us:.0f} us looks like a timeout, not a measurement")
        line = f"{arm} {tokens} {case['layer']} {us:.3f} {n}"
        print(line, flush=True)
        rows.append(line)
        del g
    (RES / f"spans_{arm}.txt").write_text("\n".join(rows) + "\n")


def merge() -> None:
    table = {}
    for arm in ("base", "rm"):
        path = RES / f"spans_{arm}.txt"
        if not path.is_file():
            raise SystemExit(f"FAIL merge: missing {path}")
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            a, tokens, layer, us, n = line.split()
            if a != arm or int(n) < 10:
                raise SystemExit(f"FAIL merge: bad row {line}")
            table[(int(tokens), layer, arm)] = float(us)
    lines = ["T layer base_us rm_us base_minus_rm", "MEASURED whole-graph median us. Ceiling is base - rm."]
    for tokens, layer in ((t, ly) for ly in ("sliding", "full") for t in (1, 8)):
        base = table[(tokens, layer, "base")]
        rm = table[(tokens, layer, "rm")]
        lines.append(f"{tokens} {layer} {base:.3f} {rm:.3f} {base - rm:.3f}")
    lines.append("rm skips _boundary1 at T<=8 when pr is bfpf. Outputs are wrong. No GO rule on this arm.")
    text = "\n".join(lines) + "\n"
    (RES / "spans.txt").write_text(text)
    print(text, flush=True)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: run.py spans|merge ...")
    cmd = sys.argv[1]
    if cmd == "spans":
        spans(sys.argv[2])
    elif cmd == "merge":
        merge()
    else:
        raise SystemExit(f"unknown {cmd}")


if __name__ == "__main__":
    main()
