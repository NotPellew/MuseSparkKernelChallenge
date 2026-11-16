#!/usr/bin/env python3
"""Write manifest/fetch_plan_ext.json and manifest/items_ext.json for the v26 extension (PREREG_m0e.md section 0.X;
serving/m0e_v2e_20261114/DECISION_fable.md section 4.2, with T3's 2026-11-14 item set). Local, stdlib only:
  python3 -I serving/m0e_20261116_v29/tools/make_plan_ext.py [--check]

v29 (the v2f job, serving/m0e_v2f_20261115/DECISION_fable.md section 4.2): the 4 items L59.r0, L59.r2, L6.r3 (the early
layer) and L38.r1 (both v16's held-out items, already in stage 3's fetch_plan.json). (v26-v28: the six sampled ranks of
layer 59, r0, r1, r2, r4, r5, r6, and the same two.) This plan fetches what stage 3's plan lacks:
- layer 59: its five small expert tensors and the two ranks' four big slices (the same ids and byte ranges as
  manifest/fetch_plan.json's form, from the pinned realprobe tensor map);
- the router of every item's layer (59, 6, 38): mlp.gate.weight (F32 [256, 8192]) and mlp.gate.e_score_correction_bias
  (F32 [256]), for routing set R.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKT = HERE.parent
RPM = PKT.parent / "m0_20261104_realprobe/manifest"
TM_MD5, MAN_MD5 = "b1cd25ebb82868d3bd67919d941a0e88", "657f5e2600cbbe3b0e8a7415843cbb17"
ESZ = {"U8": 1, "F8_E4M3": 1, "F32": 4, "BF16": 2}
PFX = "model.language_model.layers"
SMALL = ("post_expert_norm.weight", "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2", "gate_up_proj_input_scale", "down_proj_input_scale")
BIG = ("gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale")
ROUTER = ("gate.weight", "gate.e_score_correction_bias")
L59_RANKS = (0, 2)   # v29: the v2f job's items (v2f DECISION 4.2): L59.r0, L59.r2, L6.r3, L38.r1
ITEMS = [{"tag": f"L59.r{r}", "layer": 59, "rank": r, "source": "ext"} for r in L59_RANKS] + \
        [{"tag": "L6.r3", "layer": 6, "rank": 3, "source": "stage3"}, {"tag": "L38.r1", "layer": 38, "rank": 1, "source": "stage3"}]
SPECIAL = {"k_item": "L59.r0", "nsys_item": "L59.r0"}   # B1, B2, K1 and the nsys pass run on one item
CAP = 6_500_000_000
STAGE3_PLAN = json.loads((PKT / "manifest/fetch_plan.json").read_text())


def build() -> tuple:
    tmb, manb = (RPM / "tensor_map.json").read_bytes(), (RPM / "PINNED_MANIFEST.json").read_bytes()
    assert hashlib.md5(tmb).hexdigest() == TM_MD5 and hashlib.md5(manb).hexdigest() == MAN_MD5
    tm = json.loads(tmb)["tensors"]
    have = {i["id"] for i in STAGE3_PLAN["items"]}
    for it in ITEMS:   # the two stage-3 items' slices must be in stage 3's plan, layer 59's must not
        ids = [f"L{it['layer']}.{s}" for s in SMALL] + [f"L{it['layer']}.r{it['rank']}.{s}" for s in BIG]
        if it["source"] == "stage3":
            assert all(i in have for i in ids), (it, [i for i in ids if i not in have])
        else:
            assert not any(i in have for i in ids), it
    plan = []

    def add(iid, tensor, a, n, t, shape, group, L):
        plan.append({"id": iid, "group": group, "tensor": tensor, "file": t["file"], "start": a, "end": a + n,
                     "dtype": t["dtype"], "shape": shape, "layer": L})

    for s in SMALL:
        t = tm[f"{PFX}.59.mlp.experts.{s}"]
        add(f"L59.{s}", f"{PFX}.59.mlp.experts.{s}", t["start"], t["end"] - t["start"], t, t["shape"], "small", 59)
    for r in L59_RANKS:
        for s in BIG:
            t = tm[f"{PFX}.59.mlp.experts.{s}"]
            assert t["shape"][0] == 256, (s, t["shape"])
            per = ESZ[t["dtype"]]
            for d in t["shape"][1:]:
                per *= d
            add(f"L59.r{r}.{s}", f"{PFX}.59.mlp.experts.{s}", t["start"] + 32 * r * per, 32 * per, t, [32] + t["shape"][1:], "rank", 59)
    for L in sorted({it["layer"] for it in ITEMS}):
        for s in ROUTER:
            t = tm[f"{PFX}.{L}.mlp.{s}"]
            add(f"L{L}.{s}", f"{PFX}.{L}.mlp.{s}", t["start"], t["end"] - t["start"], t, t["shape"], "router", L)
    big = sum(i["end"] - i["start"] for i in plan if i["group"] == "rank")
    assert big == len(L59_RANKS) * 905_969_664, big
    routers = [i for i in plan if i["group"] == "router"]
    assert all(i["dtype"] == "F32" for i in routers) and {tuple(i["shape"]) for i in routers} == {(256, 8192), (256,)}, routers
    total = sum(i["end"] - i["start"] for i in plan)
    assert total < CAP
    fetch = {"version": 1, "purpose": "m0e_20261116_v29 extension (PREREG_m0e.md section 0.X): layer 59 ranks 0 1 2 4 5 6 and the "
             "routers of layers 6, 38, 59", "manifest_md5": MAN_MD5, "tensor_map_md5": TM_MD5, "mirror": STAGE3_PLAN["mirror"],
             "official": STAGE3_PLAN["official"], "cap_bytes": CAP, "total_bytes": total, "items": plan}
    items = {"version": 1, "items": ITEMS, **SPECIAL}
    return fetch, items


def main() -> int:
    fetch, items = build()
    out = {"manifest/fetch_plan_ext.json": json.dumps(fetch, indent=1) + "\n", "manifest/items_ext.json": json.dumps(items, indent=1) + "\n"}
    if sys.argv[1:] == ["--check"]:
        ok = all((PKT / k).read_text() == v for k, v in out.items())
        print("fetch_plan_ext.json and items_ext.json " + ("match" if ok else "DIFFER from") + " the generator")
        return 0 if ok else 1
    for k, v in out.items():
        (PKT / k).write_text(v)
    print(f"{len(fetch['items'])} ranges, {fetch['total_bytes']} bytes; {len(items['items'])} items")
    return 0


if __name__ == "__main__":
    sys.exit(main())
