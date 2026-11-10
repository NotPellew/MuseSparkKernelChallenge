#!/usr/bin/env python3
"""Write manifest/items.json and manifest/fetch_plan.json for the M0e box plan (PREREG_m0e.md section 2), from the
pinned realprobe tensor map. Local, stdlib only; run once: python3 -I serving/m0e_20261110_v17/tools/make_plan.py"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
RPM = M0E.parent / "m0_20261104_realprobe/manifest"
TM_MD5, MAN_MD5 = "b1cd25ebb82868d3bd67919d941a0e88", "657f5e2600cbbe3b0e8a7415843cbb17"
ESZ = {"U8": 1, "F8_E4M3": 1, "F32": 4, "BF16": 2}
PFX = "model.language_model.layers"
SMALL = ("post_expert_norm.weight", "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2", "gate_up_proj_input_scale", "down_proj_input_scale")
BIG = ("gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale")
# v13 (one-build patch 1f448599, BOXJOB_HANDOFF.md section 4): Part A (the small-build calibration) is removed with
# SMALL_BLOCK_BOUNDS, and so are its four items (v12: L1.r0, L31.r3, L59.r2, L59.r6) and their fetch entries.
PART_A = []
PART_B = [(17, r) for r in range(8)] + [(44, r) for r in range(8)] + [(6, 3), (24, 5), (38, 1), (52, 7)]   # held out
CAP = 25_000_000_000
# The fetcher reads its mirror / official revisions from the plan; the same pinned pair as the gate batch.
GATE_PLAN = json.loads((M0E.parent / "m0_20261104_gate/manifest/fetch_plan.json").read_text())


def main():
    tmb, manb = (RPM / "tensor_map.json").read_bytes(), (RPM / "PINNED_MANIFEST.json").read_bytes()
    assert hashlib.md5(tmb).hexdigest() == TM_MD5 and hashlib.md5(manb).hexdigest() == MAN_MD5
    tm, man = json.loads(tmb)["tensors"], json.loads(manb)
    used = {1, 2, 31, 59}
    assert not {L for L, _ in PART_B} & used, "held-out layers must be new"
    items, plan, seen_layers = [], [], set()
    for part, pairs in (("A", PART_A), ("B", PART_B)):
        for L, r in pairs:
            if L not in seen_layers:
                seen_layers.add(L)
                for s in SMALL:
                    t = tm[f"{PFX}.{L}.mlp.experts.{s}"]
                    plan.append({"id": f"L{L}.{s}", "group": "small", "tensor": f"{PFX}.{L}.mlp.experts.{s}", "file": t["file"],
                                 "start": t["start"], "end": t["end"], "dtype": t["dtype"], "shape": t["shape"], "layer": L})
            for s in BIG:
                t = tm[f"{PFX}.{L}.mlp.experts.{s}"]
                per = ESZ[t["dtype"]]
                for d in t["shape"][1:]:
                    per *= d
                a = t["start"] + 32 * r * per
                plan.append({"id": f"L{L}.r{r}.{s}", "group": f"part{part}", "tensor": f"{PFX}.{L}.mlp.experts.{s}", "file": t["file"],
                             "start": a, "end": a + 32 * per, "dtype": t["dtype"], "shape": [32] + t["shape"][1:], "layer": L})
            items.append({"part": part, "layer": L, "rank": r, "tag": f"L{L}.r{r}"})
    total = sum(i["end"] - i["start"] for i in plan)
    assert total < CAP
    (M0E / "manifest/items.json").write_text(json.dumps({"version": 1, "items": items}, indent=1) + "\n")
    (M0E / "manifest/fetch_plan.json").write_text(json.dumps({
        "version": 1, "purpose": "m0e_20261105 (PREREG_m0e.md)", "manifest_md5": MAN_MD5, "tensor_map_md5": TM_MD5,
        "mirror": GATE_PLAN["mirror"], "official": GATE_PLAN["official"], "cap_bytes": CAP, "total_bytes": total, "items": plan}, indent=1) + "\n")
    print(f"{len(items)} items ({len(PART_A)} part A, {len(PART_B)} part B), {len(plan)} ranges, {total} bytes")


if __name__ == "__main__":
    main()
