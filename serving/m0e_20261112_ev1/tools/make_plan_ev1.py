#!/usr/bin/env python3
"""Write manifest/fetch_plan_ev1.json: EP8 rank 0's checkpoint slices of every NVFP4 experts layer (1..60), from the
pinned realprobe tensor map (v23's tools/make_plan.py, the same item format, ids, mirror and official revisions).
Local, stdlib only:  python3 -I serving/m0e_20261112_ev1/tools/make_plan_ev1.py [--check]"""
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV1 = HERE.parent
RPM = EV1.parent / "m0_20261104_realprobe/manifest"
TM_MD5, MAN_MD5 = "b1cd25ebb82868d3bd67919d941a0e88", "657f5e2600cbbe3b0e8a7415843cbb17"
ESZ = {"U8": 1, "F8_E4M3": 1, "F32": 4, "BF16": 2}
PFX = "model.language_model.layers"
SMALL = ("post_expert_norm.weight", "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2", "gate_up_proj_input_scale", "down_proj_input_scale")
BIG = ("gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale")
RANK = 0
CAP = 56_000_000_000
GATE_PLAN = json.loads((EV1.parent / "m0_20261104_gate/manifest/fetch_plan.json").read_text())


def build() -> dict:
    tmb, manb = (RPM / "tensor_map.json").read_bytes(), (RPM / "PINNED_MANIFEST.json").read_bytes()
    assert hashlib.md5(tmb).hexdigest() == TM_MD5 and hashlib.md5(manb).hexdigest() == MAN_MD5
    tm = json.loads(tmb)["tensors"]
    layers = sorted({int(m.group(1)) for k in tm for m in [re.match(rf"{re.escape(PFX)}\.(\d+)\.mlp\.experts\.gate_up_proj_weight_scale$", k)] if m})
    assert layers == list(range(1, 61)), layers   # layers 0 and 61 are excluded from NVFP4 (hf_quant_config.json)
    plan = []
    for L in layers:
        for s in SMALL:
            t = tm[f"{PFX}.{L}.mlp.experts.{s}"]
            plan.append({"id": f"L{L}.{s}", "group": "small", "tensor": f"{PFX}.{L}.mlp.experts.{s}", "file": t["file"],
                         "start": t["start"], "end": t["end"], "dtype": t["dtype"], "shape": t["shape"], "layer": L})
        for s in BIG:
            t = tm[f"{PFX}.{L}.mlp.experts.{s}"]
            assert t["shape"][0] == 256, (L, s, t["shape"])
            per = ESZ[t["dtype"]]
            for d in t["shape"][1:]:
                per *= d
            a = t["start"] + 32 * RANK * per
            plan.append({"id": f"L{L}.r{RANK}.{s}", "group": "rank", "tensor": f"{PFX}.{L}.mlp.experts.{s}", "file": t["file"],
                         "start": a, "end": a + 32 * per, "dtype": t["dtype"], "shape": [32] + t["shape"][1:], "layer": L})
    total = sum(i["end"] - i["start"] for i in plan)
    big = sum(i["end"] - i["start"] for i in plan if i["group"] == "rank")
    assert big == 60 * 905_969_664, big      # stock's per-layer codes + block scales (Sol's REVIEW_final_sol.md B2)
    assert total < CAP
    return {"version": 1, "purpose": "m0e_20261112_ev1 (PREREG_ev1.md section 3): EP8 rank 0, layers 1-60",
            "manifest_md5": MAN_MD5, "tensor_map_md5": TM_MD5, "mirror": GATE_PLAN["mirror"], "official": GATE_PLAN["official"],
            "cap_bytes": CAP, "total_bytes": total, "items": plan}


def main() -> int:
    text = json.dumps(build(), indent=1) + "\n"
    dst = EV1 / "manifest/fetch_plan_ev1.json"
    if sys.argv[1:] == ["--check"]:
        ok = dst.read_text() == text
        print("fetch_plan_ev1.json " + ("matches" if ok else "DIFFERS from") + " the generator")
        return 0 if ok else 1
    dst.write_text(text)
    p = json.loads(text)
    print(f"{len(p['items'])} ranges, {p['total_bytes']} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
