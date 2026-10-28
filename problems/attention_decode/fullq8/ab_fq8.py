#!/usr/bin/env python3
"""Independent-process block A/B (B = candidate, A = base) + separately compiled A/A, judge-like graph replays
(512 MiB cold-L2 read + 300 us spin gate, minus the measured replay overhead). Adapted from ../sliding/ab.py
(same protocol, dev/kb/infra.md "A/B protocol"); verdict by dev/tools/abstat.py, ratio B/A (< 1: B faster).

  --set full8   the two scored full q_len 8 shapes (the only scored shapes the flat q_len 8 kernel serves)
                + nearby full q_len 8 batch > 1 shapes
  --set scored  all 12 scored shapes (+ the six load sums with the judge weights)

usage: ab_fq8.py run CAND [--base-file F] [--set full8|scored] [--blocks 5] [--reps 24] [--outdir D]
"""
import argparse
import hashlib
import json
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "h200"), str(ROOT / "dev/tools"), str(HERE.parent)]
BASE = HERE.parent / "rebase" / "cand_vj_hard3.py"

FULL8_SCORED = [
    "batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent",
    "batch 32, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent",
]
FULL8_NEARBY = [
    "batch 24, ctx 60000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist soft",
    "batch 8, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent",
    "batch 48, ctx 40000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist soft",
    "batch 4, ctx 30000, heads tp8, layer full, page 64, spread agentic, q_len 8, dist soft, kv_scale 0.015625",
    "batch 2, ctx 100000, heads tp8, layer full, q_len 8, page 1",
    "batch 64, ctx 20000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent",
]


def shapes_for(which):
    import harness_ad as H
    if which == "full8":
        return FULL8_SCORED + FULL8_NEARBY
    if which == "full8s":
        return FULL8_SCORED
    return list(H.SCORED)


def aa_copy(path_a, outdir):
    s = path_a.read_text()
    tag = hashlib.md5(s.encode()).hexdigest()[:6]
    s, n = re.subn(r'name=f"okc_attn_\w+?\{tag\}', 'name=f"okc_attn_aa' + tag + '{tag}', s)
    assert n == 1, "load_inline name not found"
    dst = outdir / ("aa_" + path_a.name)
    dst.write_text(s)
    return dst


def block(args):
    import torch
    import harness_ad as H
    import reference
    import replica_core as rc
    path_a = Path(args.base_file).resolve()
    path_b = Path(args.file).resolve()
    if args.mode == "aa":
        path_b = aa_copy(path_a, Path(args.outdir))
    mods = {}
    order = ["B", "A"] if args.index % 2 else ["A", "B"]
    for side in order:
        mods[side] = H.load_module(str({"A": path_a, "B": path_b}[side]))
    timer = rc.Timer(flush_mb=512, gate_us=300)
    overhead = timer.overhead(reps=20)["overhead_ns"]
    result = {}
    for shape in shapes_for(args.set):
        data, graphs, outs = {}, {}, {}
        for side in order:
            # identical fresh values and metadata per side; independent mutable KV caches
            data[side] = reference.generate_input(seed=4242 + args.index * 17, **H.parse(shape))
            graphs[side], outs[side] = rc.capture(lambda side=side: mods[side].kernel_fn(data[side]))
            graphs[side].replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data[side], reference.collect(data[side], outs[side]))
            print(f"AB_CHECK {side} {shape} {ok} {msg[:120]}", flush=True)
            if not ok:
                raise RuntimeError(msg)
        times = {"A": [], "B": []}
        for rep in range(args.reps):
            for side in (order if rep % 2 == 0 else order[::-1]):
                t = timer.time_graph(graphs[side]) - overhead
                if t <= 0:
                    raise RuntimeError("nonpositive net time")
                times[side].append(t / 1000)
        result[shape] = times
        print(f"AB_SHAPE {shape} B/A={st.median([b / a for a, b in zip(times['A'], times['B'])]):.5f}", flush=True)
        del data, graphs, outs
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    print("AB_JSON " + json.dumps(result), flush=True)


def run(args):
    from abstat import analyse, report
    if args.blocks < 5:
        raise SystemExit("need >= 5 independent blocks")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    def hashes():
        return dict(base_md5=hashlib.md5(Path(args.base_file).read_bytes()).hexdigest(),
                    candidate_md5=hashlib.md5(Path(args.file).read_bytes()).hexdigest())
    h0 = hashes()
    for name in ("verdict.json", "load_verdict.json", "ab.json", "loads.json", "partial.json"):
        (outdir / name).unlink(missing_ok=True)
    ab, aa = [], []
    for i in range(args.blocks):
        for mode in (["aa", "ab"] if i % 2 else ["ab", "aa"]):
            cmd = [sys.executable, "-u", str(Path(__file__)), "block", args.file, "--base-file", args.base_file,
                   "--mode", mode, "--index", str(i), "--reps", str(args.reps), "--set", args.set, "--outdir", str(outdir)]
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            got = []
            with (outdir / f"{mode}_{i}.log").open("w") as f:
                for line in p.stdout:
                    f.write(line)
                    f.flush()
                    print(line, end="", flush=True)
                    if line.startswith("AB_JSON "):
                        got.append(json.loads(line[8:]))
            if p.wait() != 0 or len(got) != 1:
                raise RuntimeError(f"block {mode} {i} failed; see log")
            (ab if mode == "ab" else aa).append(got[0])
            (outdir / "partial.json").write_text(json.dumps({"blocks": ab, "aa": {"blocks": aa}}))
    if hashes() != h0:
        raise RuntimeError("source changed during the A/B; no verdict")
    doc = {"blocks": ab, "aa": {"blocks": aa}, "meta": dict(**h0, reps=args.reps, set=args.set, gate_us=300, flush_mb=512)}
    (outdir / "ab.json").write_text(json.dumps(doc, indent=1))
    res = analyse(doc)
    (outdir / "verdict.json").write_text(json.dumps(res, indent=1))
    print(report(res), flush=True)
    if args.set == "scored":   # the judge's score is a geomean of per-load weighted sums
        def loads(blocks):
            ret = []
            for blk in blocks:
                ls = {}
                for B in (1, 16, 32):
                    for L in (1, 8):
                        m = [(s, t) for s, t in blk.items()
                             if s.startswith(f"batch {B}, ctx 80000,") and ("q_len 8" in s) == (L == 8)]
                        if len(m) != 2:
                            continue
                        ls[f"b{B}_q{L}_load"] = {side: [sum((46 if "sliding" in s else 16) * t[side][i] for s, t in m)
                                                        for i in range(args.reps)] for side in ("A", "B")}
                ret.append(ls)
            return ret
        ld = {"blocks": loads(ab), "aa": {"blocks": loads(aa)}}
        (outdir / "loads.json").write_text(json.dumps(ld, indent=1))
        lr = analyse(ld)
        (outdir / "load_verdict.json").write_text(json.dumps(lr, indent=1))
        print("LOAD_SUMS\n" + report(lr), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "block"])
    ap.add_argument("file")
    ap.add_argument("--base-file", default=str(BASE))
    ap.add_argument("--set", choices=["full8", "full8s", "scored"], default="full8")
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--reps", type=int, default=24)
    ap.add_argument("--outdir", default=str(HERE / "results" / "ab"))
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--mode", choices=["ab", "aa"], default="ab")
    a = ap.parse_args()
    (run if a.command == "run" else block)(a)
