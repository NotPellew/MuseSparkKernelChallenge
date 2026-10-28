"""Merge block JSONs (ab_block.py) into dev/tools/abstat.py input, judge weights (sliding 46, full 16), optional A/A dir.
usage: python3 merge_ab.py <blocks_dir> [aa_dir] > ab.json

2026-10-28 (orchestrator, from KernelLab's dev/research/merge_ab_v2.py):
- Blocks are sorted by the NUMBER in block_<i>.json (block_10 used to sort before block_2).
- Each block's identity (idx, capture/timing order, A/B paths) goes into PARALLEL top-level lists `blocks_meta` and
  `aa.blocks_meta`, NOT into the blocks. Old readers that iterate a block's keys are unaffected. abstat v2.1 uses the
  order for its order-stratified / paired per-shape test (harness diag 0469: the side captured second is ~1 % slower
  at b1; ab_block.py now alternates the capture order with the block order)."""
import glob, json, os, re, sys


def _idx(f):
    m = re.search(r"block_(\d+)\.json$", f)
    return int(m.group(1)) if m else 10 ** 9


def load(d):
    out, meta = [], []
    for f in sorted(glob.glob(f"{d}/block_*.json"), key=_idx):
        b = json.load(open(f))
        out.append({k: {"A": v["A"], "B": v["B"]} for k, v in b.items() if not k.startswith("_")})
        m = b.get("_meta", {}) if isinstance(b.get("_meta"), dict) else {}
        meta.append({"idx": _idx(f), "order": m.get("order"), "A": m.get("A"), "B": m.get("B"), "file": os.path.basename(f)})
    return out, meta


blocks, bmeta = load(sys.argv[1])
doc = {"blocks": blocks, "blocks_meta": bmeta, "merge_version": 2}
shapes = doc["blocks"][0].keys() if doc["blocks"] else []
doc["weights"] = {s: (46.0 if "sliding" in s else 16.0) for s in shapes}
if len(sys.argv) > 2:
    ab, am = load(sys.argv[2])
    doc["aa"] = {"blocks": ab, "blocks_meta": am}
json.dump(doc, sys.stdout)
