#!/usr/bin/env python3
"""Box measurement for the K8 finisher proxy.

  python3 problems/decode_layer/gluefold/run.py check fin
  python3 problems/decode_layer/gluefold/run.py spans {base,rm,fin}
  python3 problems/decode_layer/gluefold/run.py merge

Spans are whole-graph CUDA medians (cold L2, 20 reps). local_start is 0 on the span
shapes: ref_front at ctx 80000 does not fit the 20 min job, and fin-rm cancels the
shared attention and MoE. The correctness stage uses reference.case_fields.
"""
from __future__ import annotations

import importlib.util
import os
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
    "fin": HERE / "v_fin.py",
}
CHECK_CASES = (
    dict(batch=1, ctx=64, layer="sliding", q_len=1, seed=11, page=1, dist="soft", spread="fixed"),
    dict(batch=1, ctx=64, layer="sliding", q_len=8, seed=12, page=1, dist="soft", spread="fixed"),
    dict(batch=16, ctx=128, layer="sliding", q_len=1, seed=13, page=1, dist="soft", spread="agentic"),
    dict(batch=32, ctx=128, layer="sliding", q_len=1, seed=14, page=1, dist="soft", spread="agentic"),
)
SPAN_SHAPES = []
for _layer in ("sliding", "full"):
    for _batch, _q_len, _spread in ((1, 1, "fixed"), (1, 8, "fixed"), (16, 1, "agentic"), (32, 1, "agentic")):
        SPAN_SHAPES.append(dict(
            batch=_batch, ctx=80000, layer=_layer, q_len=_q_len, seed=1000 + _batch * 10 + _q_len,
            page=1, dist="soft", spread=_spread, local_start=0,
        ))


def load_module(path: pathlib.Path):
    spec = importlib.util.spec_from_file_location("gff_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_data(case, weights, routed: bool):
    fields = reference.case_fields(case, weights) if routed else {"local_start": int(case.get("local_start", 0))}
    return reference.generate_input(**{k: v for k, v in {**case, **fields}.items() if k != "local_start"},
                                    local_start=fields["local_start"])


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


def _ctr(state):
    buf = state.get("_gf_buf")
    if not buf:
        return None
    return int(buf["ctr"].item())


def check(arm: str) -> None:
    if arm != "fin":
        raise SystemExit("check is the finisher arm only")
    RES.mkdir(parents=True, exist_ok=True)
    mod = load_module(ARMS[arm])
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    print("prepare", flush=True)
    state = mod.prepare(weights)
    lines = []
    for case in CHECK_CASES:
        tokens = case["batch"] * case["q_len"]
        data = make_data(case, weights, routed=True)
        out = mod.kernel_fn(data, state)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, reference.collect(data, out), weights)
        ctr = _ctr(state)
        print(f"eager T={tokens} {case['layer']} ok={ok} ctr={ctr} {msg}", flush=True)
        if not ok or ctr != 0:
            lines.append(f"FAIL eager T={tokens} ctr={ctr} {msg}")
            (RES / "check.txt").write_text("\n".join(lines) + "\n")
            raise SystemExit(lines[-1])
        ls = int(data["local_start"].item()) if torch.is_tensor(data["local_start"]) else int(data["local_start"])
        fresh_case = dict(case)
        fresh_case["seed"] = case["seed"] + 50
        fresh = reference.generate_input(
            **{k: v for k, v in fresh_case.items() if k != "local_start"}, local_start=ls)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod.kernel_fn(data, state)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = mod.kernel_fn(data, state)
        for k, v in fresh.items():
            if isinstance(v, torch.Tensor) and k in data and torch.is_tensor(data[k]) and data[k].shape == v.shape and data[k].dtype == v.dtype:
                data[k].copy_(v)
        g.replay()
        torch.cuda.synchronize()
        ctr = _ctr(state)
        ok, msg = reference.check_implementation(fresh, reference.collect(data, gout), weights)
        print(f"graph T={tokens} ok={ok} ctr={ctr} {msg}", flush=True)
        if not ok or ctr != 0:
            lines.append(f"FAIL graph T={tokens} ctr={ctr} {msg}")
            (RES / "check.txt").write_text("\n".join(lines) + "\n")
            raise SystemExit(lines[-1])
        lines.append(f"OK T={tokens} {case['layer']} eager+graph ctr=0 {msg}")
        del g
    (RES / "check.txt").write_text("\n".join(lines) + "\n")
    print("CHECK PASS", flush=True)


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
        data = make_data(case, weights, routed=False)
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
        if arm == "fin" and _ctr(state) not in (0, None):
            raise SystemExit(f"FAIL fin counter {_ctr(state)} after span T={tokens}")
    (RES / f"spans_{arm}.txt").write_text("\n".join(rows) + "\n")


def merge() -> None:
    check_path = RES / "check.txt"
    if not check_path.is_file() or "FAIL" in check_path.read_text() or "OK " not in check_path.read_text():
        raise SystemExit(f"FAIL merge: missing or failed {check_path}")
    table = {}
    for arm in ("base", "rm", "fin"):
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
    lines = ["T layer base_us rm_us fin_us fin_minus_rm gate", "MEASURED whole-graph median us"]
    go = True
    for tokens, layer in ((t, ly) for ly in ("sliding", "full") for t in (1, 8, 16, 32)):
        base = table[(tokens, layer, "base")]
        rm = table[(tokens, layer, "rm")]
        fin = table[(tokens, layer, "fin")]
        delta = fin - rm
        gate = "T<=8" if tokens <= 8 else "report"
        if tokens <= 8 and delta > 1.0:
            go = False
        lines.append(f"{tokens} {layer} {base:.3f} {rm:.3f} {fin:.3f} {delta:.3f} {gate}")
    lines.append("GO" if go else "NO-GO")
    lines.append("rule: (finisher - removed) <= 1.0 us at every T<=8 shape (sliding and full)")
    text = "\n".join(lines) + "\n"
    (RES / "spans.txt").write_text(text)
    print(text, flush=True)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: run.py check|spans|merge ...")
    cmd = sys.argv[1]
    if cmd == "check":
        check(sys.argv[2])
    elif cmd == "spans":
        spans(sys.argv[2])
    elif cmd == "merge":
        merge()
    else:
        raise SystemExit(f"unknown {cmd}")


if __name__ == "__main__":
    main()
