#!/usr/bin/env python3
"""Judge-like graph-replay timing for every scored shape of one candidate, plus the shape's arithmetic.

  python h200/dev_roof/roof_time.py FILE --problem moe|attn [--indices 0,1,2] [--reps 21] [--out FILE]

Per shape: warm up on a side stream, capture kernel_fn as a CUDA graph, replay it `--reps` times with
replica_core.Timer (300 us spin gate + 512 MB L2 read right before the replay, exactly what okc's judge does),
report median / min / p10 of the event-timed replays, the graph-replay overhead measured the same way, and the
net time the board shows (median - overhead). One extra replay runs under torch.profiler for the per-kernel split.

The arithmetic (flops, attended tokens, distinct experts) comes from the input itself, so the roofline analysis
does not have to re-derive it. NOTHING here is a substitute for the judge; it is the dev-box replica.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

H200 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(H200))

import replica_core as rc  # noqa: E402


def shape_math(prob_name: str, data: dict) -> dict:
    import torch
    cfg = data["config"]
    out: dict = {}
    if prob_name == "muse_moe_w4a16":
        ids = data["topk_ids"].to("cpu").long()
        m = data["hidden_states"].shape[0]
        lo, cnt = int(cfg["local_start"]), int(cfg["local_count"])
        local = ((ids >= lo) & (ids < lo + cnt)).sum().item()
        touched = ids[(ids >= lo) & (ids < lo + cnt)].unique().numel()
        d_h, d_e = int(cfg["d_hidden"]), int(cfg["d_expert"])
        sel = ids[(ids >= lo) & (ids < lo + cnt)]
        buckets = torch.bincount(sel, minlength=lo + cnt)[lo:lo + cnt] if sel.numel() else torch.zeros(1)
        buckets = buckets[buckets > 0]
        pad16 = int(((buckets + 15) // 16 * 16 - buckets).sum().item()) if buckets.numel() else 0
        out.update(m=int(m), pairs=int(local), experts=int(touched),
                   bucket_max=int(buckets.max().item()) if buckets.numel() else 0,
                   bucket_min=int(buckets.min().item()) if buckets.numel() else 0,
                   bucket_mean=float(buckets.float().mean().item()) if buckets.numel() else 0.0,
                   pad16_tokens=pad16,
                   flops=2.0 * local * 3 * d_e * d_h,
                   w_bytes=float(touched) * 3 * d_e * d_h * 0.5625,
                   act_bytes=float(m) * d_h * 2 * 2)
    else:
        lens = data["seq_lens"].to("cpu")
        w = int(cfg.get("window") or 0)
        attended = sum(min(int(l), w) if w else int(l) for l in lens.tolist())
        b, q = int(cfg["batch"]), int(cfg["q_len"])
        hq, hkv, d = int(cfg["num_q_heads"]), int(cfg["num_kv_heads"]), int(cfg["head_dim"])
        out.update(batch=b, q_len=q, hq=hq, hkv=hkv, head_dim=d, window=w, lens=int(attended),
                   tokens=int(attended), flops=4.0 * attended * q * hq * d,
                   kv_bytes=float(attended) * hkv * d * 2.0,
                   q_bytes=float(b) * q * (2 * hq + 2 * hkv) * d * 2 * 2,
                   pt_bytes=float(data["page_table"].numel()) * 4.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--problem", required=True)
    ap.add_argument("--indices", default=None)
    ap.add_argument("--cases", default=None,
                    help="extra cases in TASK.md syntax, ';'-separated (no per-shape ncu; timing only)")
    ap.add_argument("--reps", type=int, default=21)
    ap.add_argument("--small-weights", default="auto", choices=["auto", "yes", "no"])
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import torch
    env = rc.gpu_env()
    small = a.small_weights == "yes" or (a.small_weights == "auto" and env["mem_gb"] < 40)
    prob = rc.Problem(a.problem, small_weights=small)
    weights = prob.make_weights(prob.scored()) if prob.has_weights else None
    path = Path(a.file).resolve()
    side = rc.Side("submission", path, "submission", prob, weights, rc.sandbox_dir("okc_roof_"), clone_weights=False)
    timer = rc.Timer(flush_mb=512, gate_us=300)
    ov = timer.overhead(reps=10)["overhead_ns"]
    cases = prob.scored()
    if a.indices == "none":
        idx = []
    elif a.indices:
        idx = [int(x) for x in a.indices.split(",")]
    else:
        idx = list(range(len(cases)))
    if a.cases:
        for text in a.cases.split(";"):
            if text.strip():
                c = rc.parse_shape(text)
                c["load"] = "nearby"
                c["weight"] = 0
                cases = cases + [c]
        idx = idx + list(range(len(prob.scored()), len(cases)))
    print(f"[roof_time] {prob.name} {path.name} overhead {ov / 1e3:.2f} us, reps {a.reps}", flush=True)

    rows = []
    for i in idx:
        case = cases[i]
        lab = rc.case_label(case)
        data = prob.make_input(case, rc.stable_seed(lab), weights)
        info = shape_math(prob.name, data)
        static = rc.clone_data(data)
        side.call(static)
        torch.cuda.synchronize()
        g, _ = rc.capture(lambda: side.call(static))
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        ts = [timer.time_graph(g) for _ in range(a.reps)]
        kernels = []
        if not a.no_profile and a.reps < 1000:
            from torch.profiler import ProfilerActivity, profile
            timer.flush()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                g.replay()
                torch.cuda.synchronize()
            agg: dict[str, list[float]] = {}
            for e in prof.profiler.kineto_results.events():
                if e.device_type() == torch.autograd.DeviceType.CUDA and e.duration_ns() > 0:
                    agg.setdefault(e.name(), []).append(e.duration_ns() / 1e3)
            kernels = sorted(({"name": k, "us": sum(v), "calls": len(v)} for k, v in agg.items()),
                             key=lambda r: -r["us"])
        med = statistics.median(ts) / 1e3
        row = dict(index=i, label=lab, load=case.get("load"), weight=int(case.get("weight", 1)),
                   floor_us=float(case.get("_floor_us", 0) or 0),
                   median_raw_us=med, best_raw_us=min(ts) / 1e3, worst_raw_us=max(ts) / 1e3,
                   p10_raw_us=sorted(ts)[len(ts) // 10] / 1e3,
                   overhead_us=ov / 1e3, median_net_us=med - ov / 1e3,
                   ncu_dur_us=None, kernels=kernels, math=info)
        rows.append(row)
        print(json.dumps(row), flush=True)
        del g, static, data
        torch.cuda.synchronize()

    doc = dict(file=str(path), problem=prob.name, overhead_us=ov / 1e3, reps=a.reps, shapes=rows)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(doc, indent=1))
        print(f"[roof_time] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
