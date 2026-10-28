import glob
import json
import os
import re
import statistics
import sys


def block_index(path):
    match = re.search(r"block_(\d+)\.json$", path)
    return int(match.group(1)) if match else 10**9


paths = sorted(glob.glob(os.path.join(sys.argv[1], "block_*.json")), key=block_index)
if not paths:
    raise SystemExit(f"no blocks in {sys.argv[1]}")
blocks = [json.load(open(path)) for path in paths]
shapes = [key for key in blocks[0] if not key.startswith("_")]
print(f"blocks={len(blocks)} orders={[b['_meta']['order'] for b in blocks]}")
print("| T | layer | SGLang us | np2w us | SGLang/np2w | block range | correct |")
print("|---:|---|---:|---:|---:|---:|---|")
for text in shapes:
    ratios_by_block = [[v["A"][i] / v["B"][i] for i in range(len(v["A"]))]
                       for b in blocks for v in [b[text]]]
    ratios = [r for block in ratios_by_block for r in block]
    block_medians = [statistics.median(block) for block in ratios_by_block]
    a = statistics.median([x for b in blocks for x in b[text]["A"]])
    c = statistics.median([x for b in blocks for x in b[text]["B"]])
    t = int(re.search(r"batch (\d+)", text).group(1))
    layer = "sliding" if "sliding" in text else "full"
    ok = all(b[text]["ok"] for b in blocks)
    print(f"| {t} | {layer} | {a:.2f} | {c:.2f} | {statistics.median(ratios):.4f} | "
          f"{min(block_medians):.4f}..{max(block_medians):.4f} | {'PASS' if ok else 'FAIL'} |")
print("MEASURED: A=SGLang baseline.py, B=np2w; median paired per-replay A/B; graph replay with cold L2 and replay cost subtracted.")
