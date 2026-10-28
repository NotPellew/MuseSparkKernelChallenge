"""Compare per-shape spans (median of 18 cold-L2 replays) between ablation runs (ablate_profile.sh).
usage: python3 ablate_compare.py <results/fusion> base_tag tag1 [tag2 ...]"""
import csv, json, math, re, statistics, sys

D = sys.argv[1]
tags = sys.argv[2:]


def spans(tag):
    order = json.load(open(f"{D}/{tag}_nsys.order.json"))
    reps = order["reps"]
    rows = list(csv.DictReader(open(f"{D}/{tag}_nsys_cuda_gpu_trace.csv")))
    rps, cur = [], None
    for r in rows:
        if "reduce_kernel" in r["Name"]:
            cur = []
            rps.append(cur)
        elif cur is not None:
            cur.append((int(r["Start (ns)"]), int(r["Duration (ns)"]), r["Name"]))
    for rp in rps:
        while rp and rp[-1][2].startswith("[CUDA memset]"):
            rp.pop()
    out = []
    for si, s in enumerate(order["shapes"]):
        rs = rps[si * reps:(si + 1) * reps][2:]
        sp = [(max(x[0] + x[1] for x in r) - r[0][0]) / 1e3 for r in rs]
        out.append((s["text"], statistics.median(sp), statistics.pstdev(sp)))
    return out


def label(t):
    b = re.search(r"batch (\d+)", t).group(1)
    return f"{'verify' if 'q_len 8' in t else 'decode'} {b} {'sliding' if 'sliding' in t else 'full'}"


S = {t: spans(t) for t in tags}
base = tags[0]
W = [46 if "sliding" in x[0] else 16 for x in S[base]]
print("| shape | " + " | ".join(f"{t} span" for t in tags) + " | " + " | ".join(f"{t} saves" for t in tags[1:]) + " |")
print("|---|" + "---|" * (2 * len(tags) - 1))
for i, (txt, sp, sd) in enumerate(S[base]):
    print(f"| {label(txt)} | " + " | ".join(f"{S[t][i][1]:.1f}" for t in tags) + " | "
          + " | ".join(f"{sp - S[t][i][1]:+.1f} ({(sp - S[t][i][1]) / sp * 100:+.1f}%)" for t in tags[1:]) + " |")
for t in tags[1:]:
    g = sum(W[i] / sum(W) * math.log(S[base][i][1] / S[t][i][1]) for i in range(len(W))) * 100
    print(f"{t}: score-weighted gain vs {base}: {g:+.2f}%")
