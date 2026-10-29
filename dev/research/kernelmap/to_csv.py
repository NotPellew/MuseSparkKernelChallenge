"""judge_replica --kernels JSON (3 runs) -> CSV: problem, side (ours|sglang), shape label, kernel, median_us, calls.
usage: python3 to_csv.py <dir>   (reads moe_r*.json / dec_r*.json; falls back to the logs' kernel tables)"""
import glob, json, os, re, statistics, sys

D = sys.argv[1]


def walk(o):
    if isinstance(o, dict):
        if "label" in o and ("kernels" in o or "baseline_kernels" in o):
            yield o
        for v in o.values():
            yield from walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk(v)


def from_json(path):
    rows = {}
    try:
        doc = json.load(open(path))
    except Exception:
        return rows
    for s in walk(doc):
        for side, key in (("ours", "kernels"), ("sglang", "baseline_kernels")):
            for k in s.get(key) or []:
                name, us, calls = k[0], float(k[1]), int(k[2])
                rows.setdefault((side, s["label"], name), []).append((us, calls))
    return rows


def from_log(path):
    """Fallback: the formatted tables (top 12 kernels per shape) in the log."""
    rows, label, side = {}, None, "ours"
    rx = re.compile(r"^(.{3,64}?)\s+([0-9.]+) µs\s+[0-9.]+%\s+(\d+)\s*$")
    for line in open(path, errors="replace"):
        line = line.rstrip("\n")
        if re.search(r"(batch|bs)=\d+", line) and "load=" in line and "µs" not in line:
            label, side = line.strip(), "ours"
        elif line.strip().startswith("SGLang:"):
            side = "sglang"
        else:
            m = rx.match(line.strip())
            if m and label and not line.strip().startswith("total"):
                rows.setdefault((side, label, m.group(1).strip()), []).append((float(m.group(2)), int(m.group(3))))
    return rows


for prob, pat in (("moe", "moe_r*.json"), ("decode", "dec_r*.json")):
    agg = {}
    for path in sorted(glob.glob(os.path.join(D, pat))):
        got = from_json(path) or from_log(path.replace(".json", ".log"))
        for k, v in got.items():
            agg.setdefault(k, []).extend(v)
    out = os.path.join(D, f"kernels_{prob}_2026-10-29.csv")
    with open(out, "w") as f:
        f.write("problem,side,shape,kernel,median_us,calls_per_replay,n_runs\n")
        for (side, label, name), v in sorted(agg.items()):
            med = statistics.median(u for u, _ in v)
            calls = statistics.median(c for _, c in v)
            f.write(f'{prob},{side},"{label}","{name}",{med:.3f},{calls:g},{len(v)}\n')
    print(f"wrote {out}: {len(agg)} rows")
