import csv
import json
import re
import statistics
import sys


prefix = sys.argv[1]
order = json.load(open(prefix + ".order.json"))
rows = list(csv.DictReader(open(prefix + "_cuda_gpu_trace.csv")))
reps = order["reps"]
replays = []
current = None
for row in rows:
    name = row["Name"]
    if "at::native::reduce_kernel" in name:
        current = []
        replays.append(current)
        continue
    if current is not None:
        current.append({
            "start": int(row["Start (ns)"]),
            "dur": int(row["Duration (ns)"]),
            "name": name,
            "grid": row["GrdX"],
            "block": row["BlkX"],
        })
for replay in replays:
    while replay and replay[-1]["name"].startswith("[CUDA memset]"):
        replay.pop()
assert len(replays) == reps * len(order["shapes"]), (len(replays), reps, len(order["shapes"]))


def short(name):
    name = name.replace("void ", "")
    match = re.match(r"(?:<unnamed>::|okc::|qb_[0-9a-f]+::)?([A-Za-z_0-9]+)(<[^>(]*>)?", name)
    if not match:
        return name[:48]
    template = re.sub(r"\(int\)|\(bool\)", "", match.group(2) or "")
    return (match.group(1) + template)[:72]


def category(name, stage):
    lower = name.lower()
    if "attn" in lower or "flash" in lower:
        return "attention", "o"
    if "_boundary1" in name or "_bnd1" in name:
        return "boundaries", "pooler+router"
    if "_route" in name:
        return "route", "moe"
    if "moe" in lower or "marlin" in lower:
        return "MoE", "unpooler"
    if "_boundary2" in name or "_bnd2" in name:
        return "boundaries", "done"
    if "_normgate" in name:
        return "norm-gate", stage
    if stage in ("qkv", "o", "pooler+router", "unpooler"):
        return stage, stage
    return "other", stage


def summarize(replay):
    span = max(k["start"] + k["dur"] for k in replay) - replay[0]["start"]
    stage = "qkv"
    cats = {}
    for kernel in replay:
        cat, stage = category(kernel["name"], stage)
        cats[cat] = cats.get(cat, 0) + kernel["dur"]
    cats["dense total"] = sum(cats.get(cat, 0) for cat in ("qkv", "o", "pooler+router", "unpooler"))
    cats["launch/PDL residual"] = span - sum(k["dur"] for k in replay)
    cats["span"] = span
    return cats


all_summaries = []
print("# np2w T=32 vs T=33 nsys graph-node spans")
print()
print("MEASURED on okc-h200p, job 0509-nearby-step1; 20 cold-L2 replays per shape, first two excluded from medians.")
print("Durations are nsys kernel durations. `launch/PDL residual` = graph span - sum(kernel durations), so it includes gaps minus overlap; it is not a standalone launch measurement.")
print()
for si, shape in enumerate(order["shapes"]):
    selected = replays[si * reps:(si + 1) * reps][2:]
    count = statistics.mode(len(replay) for replay in selected)
    selected = [replay for replay in selected if len(replay) == count]
    summaries = [summarize(replay) for replay in selected]
    all_summaries.append(summaries)
    label = f"T={shape['T']} {'sliding' if 'sliding' in shape['text'] else 'full'}"
    print(f"## {label}")
    print()
    print(f"Median span: {statistics.median(s['span'] for s in summaries) / 1e3:.3f} us; {count} graph nodes; {len(selected)} replays.")
    print()
    print("| # | category | kernel | grid | duration us | increment us | gap to next us |")
    print("|---:|---|---|---:|---:|---:|---:|")
    positions = []
    for ki in range(count):
        kernels = [replay[ki] for replay in selected]
        stage = "qkv" if ki == 0 else positions[-1]["next_stage"]
        cat, next_stage = category(kernels[0]["name"], stage)
        start = statistics.median(k["start"] - replay[0]["start"] for k, replay in zip(kernels, selected)) / 1e3
        end = statistics.median(k["start"] + k["dur"] - replay[0]["start"] for k, replay in zip(kernels, selected)) / 1e3
        dur = statistics.median(k["dur"] for k in kernels) / 1e3
        previous_end = positions[-1]["end"] if positions else 0.0
        positions.append({"cat": cat, "next_stage": next_stage, "end": end, "start": start})
        print(f"| {ki} | {cat} | `{short(kernels[0]['name'])}` | {kernels[0]['grid']} | {dur:.3f} | {end - previous_end:.3f} | ", end="")
        if ki + 1 < count:
            next_start = statistics.median(replay[ki + 1]["start"] - replay[0]["start"] for replay in selected) / 1e3
            print(f"{next_start - end:+.3f} |")
        else:
            print(" |")
    print()

print("## Stage attribution: T=33 minus T=32")
print()
print("| layer | category | T=32 us | T=33 us | delta us |")
print("|---|---|---:|---:|---:|")
for layer_index, layer in enumerate(("sliding", "full")):
    before = all_summaries[layer_index]
    after = all_summaries[layer_index + 2]
    cats = ["qkv", "o", "pooler+router", "unpooler", "dense total", "MoE", "pooler+router", "norm-gate",
            "attention", "route", "boundaries", "other", "launch/PDL residual", "span"]
    seen = set()
    for cat in cats:
        if cat in seen:
            continue
        seen.add(cat)
        a = statistics.median(s.get(cat, 0) for s in before) / 1e3
        b = statistics.median(s.get(cat, 0) for s in after) / 1e3
        if cat == "pooler+router":
            label = "pooler+router dense"
        else:
            label = cat
        print(f"| {layer} | {label} | {a:.3f} | {b:.3f} | {b - a:+.3f} |")
    print()
