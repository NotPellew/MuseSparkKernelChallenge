#!/usr/bin/env python3
"""Writes the gate measurement's fixed inputs (run once on the dev PC, before PREREG.md is sealed):

  python3 -I serving/m0_20261104_gate/local/make_plan.py

manifest/items.json      the 21 (layer, rank) items: 9 fallbacks, 8 forced-sweep failures, 4 passing controls (PREREG 2),
                         each with its failing gate instances as the batch recorded them
manifest/expected_gates.json  every recomputed self-test gate value the batch recorded for these items (the reproduction check)
manifest/fetch_plan.json the realprobe plan's own items for these slices (same ids, files, byte ranges), in item order
Sources (md5 recorded in the outputs): the batch record h200/results/realprobe2_20261104T141417Z/rerun_results/02_q1/run/
stage_q1.json and serving/m0_20261104_realprobe/manifest/fetch_plan.json.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
GATE = HERE.parent
REPO = GATE.parents[1]
RP = REPO / "serving/m0_20261104_realprobe"
Q1 = REPO / "h200/results/realprobe2_20261104T141417Z/rerun_results/02_q1/run/stage_q1.json"
FALLBACK = [(1, 0), (1, 3), (1, 6), (2, 0), (2, 1), (31, 3), (31, 6), (59, 2), (59, 6)]
FORCED = [(2, 4), (2, 7), (31, 1), (31, 4), (31, 7), (59, 0), (59, 4), (59, 5)]
CONTROLS = [(1, 1), (2, 2), (31, 0), (59, 1)]   # PREREG 2: per layer, the lowest rank whose full sweep passed every gate
BIG = ("gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale")
SMALL = ("post_expert_norm.weight", "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2", "gate_up_proj_input_scale",
         "down_proj_input_scale")
SERVING_SHORT = {"T16", "T128", "iso32", "iso128", "empty"}


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def main() -> int:
    q1 = json.loads(Q1.read_text())
    by = {(i["layer"], i["rank"]): i for i in q1["items"]}
    items, expected = [], {}
    for role, lst in (("fallback", FALLBACK), ("forced", FORCED), ("control", CONTROLS)):
        for L, r in lst:
            it = by[(L, r)]
            serving = None if it["admission_mode"] == "full" else SERVING_SHORT
            fails = []
            gates = {}
            for g in it["replay"]["gates"]:
                lab = g["label"]
                vals = {k: g[k] for k in ("row", "batch", "expert") if k in g}
                gates[lab] = vals
                if g["pass"] is False:
                    scope = "serving" if serving is None or lab in serving else "forced"
                    if lab == "T<8 pooled":
                        fails.append({"case": "pooled", "gate": "pooled", "value": g["batch"], "bound": 1e-3, "scope": scope})
                        continue
                    for kind, bound in (("row", 5.2e-3), ("batch", 1.2e-3), ("expert", 2.8e-3)):
                        if kind in g and not g[kind] < bound and not (kind == "batch" and lab.startswith("T") and int(lab[1:]) < 8):
                            fails.append({"case": lab, "gate": kind, "value": g[kind], "bound": bound, "scope": scope})
            if role == "control":
                assert not fails, (L, r)
                assert all(g["pass"] for g in it["replay"]["gates"]), (L, r)
            else:
                assert fails, (L, r)
            items.append({"layer": L, "rank": r, "role": role, "batch_path": it["path"], "admission_mode": it["admission_mode"], "failing": fails})
            expected[f"L{L}.r{r}"] = gates
    n_inst = sum(len(i["failing"]) for i in items)
    src = {"stage_q1": str(Q1.relative_to(REPO)), "stage_q1_md5": md5(Q1)}
    (GATE / "manifest/items.json").write_text(json.dumps({"source": src, "items": items, "failing_gate_instances": n_inst}, indent=1))
    (GATE / "manifest/expected_gates.json").write_text(json.dumps({"source": src, "gates": expected}, indent=1))
    rp_plan_path = RP / "manifest/fetch_plan.json"
    rp_plan = json.loads(rp_plan_path.read_text())
    byid = {i["id"]: i for i in rp_plan["items"]}
    sel, seen = [], set()
    for it in items:
        L, r = it["layer"], it["rank"]
        for s in SMALL:
            iid = f"L{L}.{s}"
            if iid not in seen:
                seen.add(iid)
                sel.append(byid[iid])
        for s in BIG:
            sel.append(byid[f"L{L}.r{r}.{s}"])
    total = sum(i["end"] - i["start"] for i in sel)
    plan = {"version": 1, "purpose": "m0_20261104_gate (PREREG.md)", "manifest_md5": rp_plan["manifest_md5"], "tensor_map_md5": rp_plan["tensor_map_md5"],
            "mirror": rp_plan["mirror"], "official": rp_plan["official"], "cap_bytes": 25_000_000_000, "total_bytes": total,
            "source_plan": str(rp_plan_path.relative_to(REPO)), "source_plan_md5": md5(rp_plan_path), "items": sel}
    assert total <= 20_000_000_000, total
    (GATE / "manifest/fetch_plan.json").write_text(json.dumps(plan, indent=1))
    print(f"{len(items)} items ({n_inst} failing gate instances); plan {len(sel)} slices, {total} B ({total / 1e9:.3f} GB), cap 25e9")
    for i in items:
        print(f"  L{i['layer']} r{i['rank']} {i['role']}: " + "; ".join(f"{f['case']} {f['gate']} {f['value']:.4e} ({f['scope']})" for f in i["failing"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
