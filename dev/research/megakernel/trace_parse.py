#!/usr/bin/env python3
"""Parse the stack-spans nsys GPU traces (20 cold-L2 graph replays/shape) into per-shape per-kernel tables.
Inputs: problems/decode_layer/o7splitk/results/stks8b_{1_cand_v2bw4,3_cand_stack8b}_nsys{.order.json,_cuda_gpu_trace.csv}
Replay delimiter: the cold-L2 flush `reduce_kernel` (then the graph's kernels until the next [CUDA memset]/reduce_kernel).
Per kernel: median over replays (first 2 dropped) of start-from-first-kernel, duration, end, gap-to-previous-end.
Usage: python3 -I trace_parse.py > out.json   (also importable: load(tag) -> dict)"""
import csv, json, os, statistics, sys

R = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/o7splitk/results"
TAGS = {"v2bw4": "stks8b_1_cand_v2bw4", "stack8b": "stks8b_3_cand_stack8b"}


def role(name):
    n = name
    if "reduce_kernel" in n: return "FLUSH"
    if "attn_kernel" in n: return "attn"
    if "moe_fused" in n: return "moe"
    if "_boundary1" in n: return "b1"
    if "_boundary2" in n: return "b2"
    if "_route" in n: return "route"
    return "gemm"


def load(tag):
    d = TAGS[tag]
    order = json.load(open(f"{R}/{d}_nsys.order.json"))
    rows = list(csv.DictReader(open(f"{R}/{d}_nsys_cuda_gpu_trace.csv")))
    reps, replays, cur = order["reps"], [], None
    for r in rows:
        if "reduce_kernel" in r["Name"]:
            cur = []; replays.append(cur); continue
        if cur is not None and not r["Name"].startswith("[CUDA"):
            cur.append((int(r["Start (ns)"]), int(r["Duration (ns)"]), r["Name"], int(r["GrdX"] or 0), int(r["GrdY"] or 0)))
    out = {}
    for si, s in enumerate(order["shapes"]):
        rs = replays[si * reps:(si + 1) * reps][2:]
        cnt = statistics.mode(len(r) for r in rs)
        rs = [r for r in rs if len(r) == cnt]
        names = [k[2] for k in rs[0]]
        roles = [role(n) for n in names]
        # gemm roles by position: before attn = qkv; between attn and b1/route/moe = o ; then pr (maybe 2: pooler, router); after moe = un
        ia = roles.index("attn"); im = roles.index("moe")
        lab = []
        for i, r in enumerate(roles):
            if r != "gemm": lab.append(r); continue
            if i < ia: lab.append("qkv")
            elif i > im: lab.append("un")
            else:
                # first gemm after attn is o ; the rest before moe are pr / router
                prior = [l for l in lab[ia + 1:] if l in ("o", "pr", "rt2")]
                lab.append("o" if not prior else ("pr" if "pr" not in prior else "rt2"))
        m = lambda f: statistics.median(f(r) for r in rs) / 1e3
        ks = []
        for i in range(cnt):
            st = lambda r, i=i: r[i][0] - r[0][0]
            en = lambda r, i=i: r[i][0] + r[i][1] - r[0][0]
            gap = (lambda r, i=i: r[i][0] - (r[i - 1][0] + r[i - 1][1])) if i else (lambda r: 0)
            ks.append(dict(role=lab[i], name=names[i][:48], grid=[rs[0][i][3], rs[0][i][4]],
                           start=m(st), dur=m(lambda r, i=i: r[i][1]), end=m(en), gap=m(gap)))
        out[si] = dict(text=s["text"], T=s["T"], n=len(rs), span=m(lambda r: r[-1][0] + r[-1][1] - r[0][0]), kernels=ks,
                       span_all=[(r[-1][0] + r[-1][1] - r[0][0]) / 1e3 for r in rs])
    return out


if __name__ == "__main__":
    res = {t: load(t) for t in TAGS}
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace_tables.json"), "w"), indent=1)
    for t, d in res.items():
        print("==", t)
        for si, s in d.items():
            print(f"{si:>2} {s['text'][:42]:42s} T{s['T']:<3} n={s['n']} span {s['span']:.2f}")
            for k in s["kernels"]:
                print(f"     {k['role']:6s} {k['name'][:30]:30s} grid{k['grid']} start {k['start']:7.2f} dur {k['dur']:6.2f} end {k['end']:7.2f} gap {k['gap']:+.2f}")
