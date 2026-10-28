"""merge_ab v2 (KernelLab 2026-10-28): like problems/decode_layer/rebase/lab/merge_ab.py, but KEEPS each block's
identity so abstat v2.1 can pair A/B block i with A/A block i.

Differences from merge_ab.py:
  - blocks are sorted by the NUMBER in block_<i>.json (merge_ab.py sorts by filename: block_10 < block_2);
  - each block carries "_meta": {"idx": i, "order": "AB"|"BA"|None, "A": path, "B": path} from ab_block.py's _meta;
  - a block that is missing in one dir simply has no partner (pairing is by idx, never by list position).
Same output keys otherwise (blocks, weights, aa.blocks); abstat v1/v2 ignore nothing new except they must skip
"_meta" (v2.1 does; v1/v2 _block_ratios would choke on it, so feed v2_1 only).
usage: python3 dev/research/merge_ab_v2.py <blocks_dir> [aa_dir] > ab.json"""
import glob, json, os, re, sys


def load(d):
    out = []
    files = glob.glob(f"{d}/block_*.json")
    def idx(f):
        m = re.search(r"block_(\d+)\.json$", f)
        return int(m.group(1)) if m else 10**9
    for f in sorted(files, key=idx):
        b = json.load(open(f))
        meta = b.get("_meta", {})
        blk = {k: {"A": v["A"], "B": v["B"]} for k, v in b.items() if not k.startswith("_")}
        blk["_meta"] = {"idx": idx(f), "order": meta.get("order"), "A": meta.get("A"), "B": meta.get("B"),
                        "file": os.path.basename(f)}
        out.append(blk)
    return out


doc = {"blocks": load(sys.argv[1]), "merge_version": 2}
shapes = [k for k in doc["blocks"][0] if not k.startswith("_")] if doc["blocks"] else []
doc["weights"] = {s: (46.0 if "sliding" in s else 16.0) for s in shapes}
if len(sys.argv) > 2:
    doc["aa"] = {"blocks": load(sys.argv[2])}
json.dump(doc, sys.stdout)
