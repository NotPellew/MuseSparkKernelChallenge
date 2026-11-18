"""Extract just L59/r0, shared scales, norm and router from the sealed v28 fetch manifest."""
import json
from pathlib import Path
import sys

repo = Path(__file__).resolve().parents[4]
base = repo / "serving/m0e_20261116_v28/manifest/fetch_plan_ext.json"
plan = json.loads(base.read_text())
suffixes = ("r0.gate_up_proj", "r0.gate_up_proj_weight_scale", "r0.down_proj", "r0.down_proj_weight_scale",
            "post_expert_norm.weight", "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2",
            "gate_up_proj_input_scale", "down_proj_input_scale", "gate.weight", "gate.e_score_correction_bias")
ids = {"L59." + s for s in suffixes}
items = [i for i in plan["items"] if i["id"] in ids]
if len(items) != len(ids) or set(i["id"] for i in items) != ids:
    raise ValueError("incomplete L59/r0 manifest")
total = sum(i["end"] - i["start"] for i in items)
if not 900_000_000 < total < 1_000_000_000:
    raise ValueError("unexpected fetch size")
plan.update(items=items, total_bytes=total, cap_bytes=1_300_000_000, purpose="B one-rank real-weight comparison")
if sys.argv[1] == "-":
    print("SLICES", len(items), total)
else:
    Path(sys.argv[1]).write_text(json.dumps(plan, indent=2))

