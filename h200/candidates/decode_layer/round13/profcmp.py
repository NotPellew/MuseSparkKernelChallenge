"""Compare the judge profiles (profiles/*.txt) of two decode-layer runs per scored shape: the scored table (sglang / yours us and
speedup), the MoE kernels' GPU time (moe_gemm K1 + K2, moe_combine; under DFL a K2's time includes its wait for K1, so the sum
double-counts the overlap: compare like with like), total and GPU-busy time.
usage: python o13/profcmp.py <a.txt> <b.txt>   (a = board / b = candidate)"""
import re, sys


def parse(path):
    t = open(path).read()
    shapes = {}
    for m in re.finditer(r"^(batch=\S+ ctx=\d+ .*?layer=(?:sliding|full) load=(?:decode|verify) \d+.*?)\s{2,}([\d.]+)\s+([\d.]+)\s+([\d.]+)x", t, re.M):
        shapes[m.group(1).strip()] = dict(sglang=float(m.group(2)), yours=float(m.group(3)), sp=float(m.group(4)))
    blocks = re.split(r"\nprofile \d+: ", t)[1:]
    for b in blocks:
        head = b.split("\n", 1)[0].strip()
        key = next((k for k in shapes if k.startswith(head[:60]) or head.startswith(k[:60])), None)
        if key is None:
            continue
        moe = {}
        for line in b.split("\n"):
            m = re.match(r"(void )?(moe::moe_\w+)<([^>]*)>?.*?\s([\d.]+) µs\s+[\d.]+%\s+(\d+)", line)
            if m:
                moe[m.group(2) + "<" + m.group(3)[:24]] = float(m.group(4))
        tot = re.search(r"^total\s+([\d.]+) µs", b, re.M)
        busy = re.search(r"GPU busy.*?([\d.]+) µs", b)
        shapes[key].update(moe=moe, total=float(tot.group(1)) if tot else None, busy=float(busy.group(1)) if busy else None)
    return shapes


a, b = parse(sys.argv[1]), parse(sys.argv[2])
print(f"{'shape':70s} {'A us':>7s} {'B us':>7s} {'A sp':>6s} {'B sp':>6s} {'sp B/A':>7s} | MoE kernels A -> B | busy A -> B")
import math
gs = []
for k in a:
    if k not in b:
        continue
    x, y = a[k], b[k]
    gs.append(y["sp"] / x["sp"])
    ma = " + ".join(f"{v:.1f}" for v in x.get("moe", {}).values())
    mb = " + ".join(f"{v:.1f}" for v in y.get("moe", {}).values())
    print(f"{k[:70]:70s} {x['yours']:7.1f} {y['yours']:7.1f} {x['sp']:6.3f} {y['sp']:6.3f} {y['sp'] / x['sp']:7.4f} | {ma} -> {mb} | {x.get('busy')} -> {y.get('busy')}")
if gs:
    print("geo-mean speedup ratio B/A over", len(gs), "shapes:", round(math.exp(sum(map(math.log, gs)) / len(gs)), 4))
