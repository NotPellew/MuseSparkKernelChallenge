"""Merge block JSONs (ab_block.py) into dev/tools/abstat.py input, judge weights (sliding 46, full 16), optional A/A dir.
usage: python3 merge_ab.py <blocks_dir> [aa_dir] > ab.json"""
import glob, json, sys

def load(d):
    out = []
    for f in sorted(glob.glob(f"{d}/block_*.json")):
        b = json.load(open(f))
        out.append({k: {"A": v["A"], "B": v["B"]} for k, v in b.items() if not k.startswith("_")})
    return out

doc = {"blocks": load(sys.argv[1])}
shapes = doc["blocks"][0].keys() if doc["blocks"] else []
doc["weights"] = {s: (46.0 if "sliding" in s else 16.0) for s in shapes}
if len(sys.argv) > 2:
    doc["aa"] = {"blocks": load(sys.argv[2])}
json.dump(doc, sys.stdout)
