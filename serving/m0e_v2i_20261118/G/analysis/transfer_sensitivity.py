"""Replace only stand-in transfer time; show how much of the result depends on exposure."""
import csv
import json
from pathlib import Path
from statistics import geometric_mean
import runpy

p=Path(__file__).resolve().parents[1]
model=runpy.run_path(str(p/"analysis/budget.py"))
evidence=p/"evidence"
cells,estimates,overlap=[],[],[]
for tag,folder in [("replicate",evidence/"replicate"),("qualification",evidence)]:
    data=json.loads((folder/"router_overlap.json").read_text())
    assert data["patch_md5"]==json.loads((evidence/"stage_pins.json").read_text())["md5"]
    measured,copy=0.,0.
    for c in data["cells"]:
        times = {name: record["ms"] for name, record in c["isolated"].items()}
        pool = times["pool_gemm_norm"] + times["pool_copy"]
        for arm, before, side, after in (
            ("F", times["wide_copy"], times["router_F"] + times["top8"], 0.),
            ("G", 0., times["router_G"], times["logit_copy"] + times["top8"]),
        ):
            overlap.append(dict(run=tag, tokens=c["rows"], arm=arm,
                isolated_sum_ms=before+pool+side+after,
                ideal_branch_overlap_ms=before+max(pool,side)+after,
                measured_combined_ms=c["combined_ms"][arm]))
        ns=sum(1 for chunk in model["chunks"] if chunk["rows"]==c["rows"])
        if not ns:
            continue
        isolated=c["isolated"]
        delta=c["combined_ms"]["F"]-c["combined_ms"]["G"]
        transfer=isolated["wide_copy"]["ms"]-isolated["logit_copy"]["ms"]
        calls=ns*model["n"]
        measured+=calls*delta/1000
        copy+=calls*transfer/1000
        cells.append(dict(run=tag,tokens=c["rows"],calls=calls,combined_delta_ms=delta,
            local_transport_delta_ms=transfer,remaining_delta_ms=delta-transfer))
    # All arms do the same math and two collectives; the RTX kernel timings contain
    # concurrency and scheduling. Their small net residual is an uncertain proxy.
    initial_fill=sum(x["G_fill_write_bytes"] for x in model["chunks"])/3e12
    for exposed in (.9,1.):
        for scale in (0.,.2,.4):
            delta=exposed*model["send"]/300e9+scale*(measured-copy)-initial_fill
            values=model["project"](delta,"partial")
            score=geometric_mean(v["rank_ratio"] for v in values)
            estimates.append(dict(run=tag,RTX_combined_delta_s=measured,RTX_standin_delta_s=copy,
                rank_send_GBs=300,exposure=exposed,RTX_residual_scaling=scale,
                initial_fill_s=initial_fill,model_prompt_s=delta,model_score=score,
                model_gain_pct=100*(score/model["base"]-1)))
model["write"]("overlap_residuals.csv",cells)
model["write"]("transfer_sensitivity.csv",estimates)
model["write"]("overlap_scenarios.csv",overlap)
