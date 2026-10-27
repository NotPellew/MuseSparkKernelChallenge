"""Summarise the confirmation lab (r11 kernel_fn vs F.linear at every m): per layer, ratios at F.linear-routed m (same call: noise),
at ours-routed non-scored m, at scored m; clusters of consecutive F.linear-routed m below 0.97; lab-1 positions.
usage: python3 dev/r11/analyze_lab2.py <log> [lab1.log]"""
import re
import sys

OURS = {'o': ((1, 32), (48, 64)), 'pooler': ((1, 64),), 'qkv_gate': ((1, 16),), 'unpooler': ((1, 32), (64, 64))}
SC = (1, 8, 16, 32, 128, 256)
names = {"poo": "pooler", "unp": "unpooler", "qkv": "qkv_gate", "o": "o"}


def load(path):
    d = {}
    for line in open(path).read().splitlines():
        mt = re.match(r"LABR (\w+) (.*)", line)
        if mt:
            d[names[mt.group(1)]] = {int(p.split(":")[0]): int(p.split(":")[1]) / 100 for p in mt.group(2).split()}
    return d


def routed(layer, m):
    if m in SC:
        return "scored"
    for lo, hi in OURS[layer]:
        if lo <= m <= hi:
            return "ours"
    return "lin"


d2 = load(sys.argv[1])
d1 = load(sys.argv[2]) if len(sys.argv) > 2 else {}
for layer, rows in d2.items():
    by = {"lin": [], "ours": [], "scored": []}
    for m, v in sorted(rows.items()):
        by[routed(layer, m)].append((m, v))
    lin = [v for _, v in by["lin"]]
    lin_s = sorted(lin)
    print(f"{layer:9s} F.linear-routed n={len(lin)} min {lin_s[0]:.2f} p5 {lin_s[len(lin) // 20]:.2f} median {lin_s[len(lin) // 2]:.2f} "
          f"p95 {lin_s[-1 - len(lin) // 20]:.2f} max {lin_s[-1]:.2f}; outside [0.97,1.03]: {sum(1 for v in lin if v < 0.97 or v > 1.03)}")
    low = [(m, v) for m, v in by["lin"] if v < 0.97]
    print(f"          F.linear-routed m below 0.97: {low}")
    print(f"          ours-routed non-scored: n={len(by['ours'])} min {min(v for _, v in by['ours']):.2f}" if by["ours"] else "")
    print(f"          scored: {' '.join(f'{m}:{v:.2f}' for m, v in by['scored'])}")
    if d1.get(layer):
        rep = [(m, d1[layer][m], v) for m, v in by["lin"] if m in d1[layer] and abs(d1[layer][m] - 1) >= 0.04]
        print(f"          lab-1 deviations >= 4% at what is now F.linear: (m, lab1, lab2) {rep}")
for line in open(sys.argv[1]).read().splitlines():
    if line.startswith(("LABN", "LABROU", "[lab]", "[prepare]")):
        print(line[:700])
