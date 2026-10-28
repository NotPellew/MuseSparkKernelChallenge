#!/usr/bin/env python3
"""Multi-arm block screen of lab variants (dev/kb/infra.md A/B protocol): each block is ONE fresh process that loads
base, base2 (separately built copy: the A/A arm) and the candidate arms, captures one graph per arm per shape on
identical inputs, and interleaves the arms every rep (rotating order, reversed on odd reps) under cold-L2 + 300 us
gate replays. >= 5 blocks. abstat verdict per arm (B = arm, A = base) with the base/base2 blocks as the A/A control.
usage: multiarm.py run --arms pf2 pf3 [--blocks 5] [--reps 20] [--set full8] --outdir D
"""
import argparse, json, statistics as st, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "h200"), str(ROOT / "dev/tools"), str(HERE.parent), str(HERE)]


def block(a):
    import torch, harness_ad as H, reference, replica_core as rc
    from phase0 import load
    from ab_fq8 import shapes_for
    arms = ["base", "base2"] + a.arms
    if a.index % 2:
        arms = arms[::-1]
    mods = {}
    for n in arms:   # "variant@W": that build with the host's q_len 8 flat share OKC_W0_L8 = W (/2048)
        mods[n] = load(n.split("@")[0])
        if "@" in n:
            mods[n].OKC_W0_L8 = int(n.split("@")[1])
    timer = rc.Timer(flush_mb=512, gate_us=300)
    ov = timer.overhead(reps=20)["overhead_ns"]
    res = {}
    for shape in shapes_for(a.set):
        data = reference.generate_input(seed=6100 + a.index * 31, **H.parse(shape))
        g, outs = {}, {}
        for n in arms:
            g[n], outs[n] = rc.capture(lambda n=n: mods[n].kernel_fn(data))
            g[n].replay(); torch.cuda.synchronize()
            if n.startswith("no"):   # ablation arms (nocomp*) give wrong results by design: timing only
                continue
            ok, msg = reference.check_implementation(data, reference.collect(data, outs[n]))
            if not ok:
                raise SystemExit(f"REF FAIL {n} {shape} {msg}")
        t = {n: [] for n in arms}
        for rep in range(a.reps):
            k = rep % len(arms)
            order = arms[k:] + arms[:k]
            for n in (order[::-1] if rep % 2 else order):
                t[n].append((timer.time_graph(g[n]) - ov) / 1000)
        res[shape] = t
        print("MA_SHAPE", shape, " ".join(f"{n}={st.median(t[n]):.2f}" for n in arms), flush=True)
        del g, outs, data; torch.cuda.synchronize(); torch.cuda.empty_cache()
    print("MA_JSON " + json.dumps(res), flush=True)


def run(a):
    from abstat import analyse, report
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    blocks = []
    for i in range(a.blocks):
        cmd = [sys.executable, "-u", __file__, "block", "--index", str(i), "--reps", str(a.reps), "--set", a.set, "--arms", *a.arms]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        (out / f"block_{i}.log").write_text(p.stdout + p.stderr)
        got = [json.loads(l[8:]) for l in p.stdout.splitlines() if l.startswith("MA_JSON ")]
        print("".join(l + "\n" for l in p.stdout.splitlines() if l.startswith(("MA_SHAPE", "REF"))), end="", flush=True)
        if p.returncode or len(got) != 1:
            raise SystemExit(f"block {i} failed rc={p.returncode}: {p.stderr[-2000:]}")
        blocks.append(got[0])
    (out / "raw.json").write_text(json.dumps(blocks))
    aa = {"blocks": [{s: {"A": b[s]["base"], "B": b[s]["base2"]} for s in b} for b in blocks]}
    for arm in a.arms:
        doc = {"blocks": [{s: {"A": b[s]["base"], "B": b[s][arm]} for s in b} for b in blocks], "aa": aa}
        r = analyse(doc)
        (out / f"verdict_{arm}.json").write_text(json.dumps(r, indent=1))
        print(f"===== ARM {arm} (B) vs base (A)\n" + report(r), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "block"])
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--set", default="full8")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--outdir", default=str(HERE / "results" / "ma"))
    a = ap.parse_args()
    (run if a.command == "run" else block)(a)
