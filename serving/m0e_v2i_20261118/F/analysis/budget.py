"""Serving-rung sensitivity for pre-expert RMSNorm placement and D's host changes."""
import csv
import json
import math
from pathlib import Path
from statistics import geometric_mean

p = Path(__file__).resolve().parents[1]
out = p / "evidence"
serving = p.parents[1]
d_rows = list(csv.DictReader((p.parent / "D/evidence/sensitivity.csv").open()))
config = json.loads(next((serving / "tools/tiny_muse_297e54fd/ref").glob("meta*NVFP4_config.json")).read_text())["text_config"]
b, e = [json.loads(next((p.parent / a).glob("scored_run*.json")).read_text())["result"] for a in ("B", "E")]
for result in (b, e):
    assert result["passed"] and result["gpus"] == 8
log = next((p.parent / "E").glob("scored_run*.log")).read_text()
for rank in range(8):
    assert any(f"TP{rank} EP{rank}]" in x and "residual boundaries enabled=True" in x for x in log.splitlines())

def write(name, rows):
    with (out / name).open("w") as fp:
        w = csv.DictWriter(fp, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def rate_at(curve, target):
    # Same log-log interpolation and endpoint handling as D's sensitivity model.
    curve = sorted(curve)
    if target <= curve[0][0]:
        return curve[0][1]
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if target <= x1:
            return y0 * (y1 / y0)**(math.log(target / x0) / math.log(x1 / x0))
    return curve[-1][1]

tokens = e["shape"]["first_turn"]
h = config["moe_hidden_size"]
manifest = json.loads((serving / "m0_20261104_realprobe/manifest/tensor_map.json").read_text())["tensors"]
layers = [i for i in range(config["num_hidden_layers"])
          if f"model.language_model.layers.{i}.mlp.experts.down_proj_weight_scale" in manifest]
assert len(layers) == 60 and "60 experts layers: 60 fast" in log
n = len(layers)
tp = 8
rows_by_chunk = [min(16384, tokens - start) for start in range(0, tokens, 16384)]
traffic = []
for t in rows_by_chunk:
    local = (t + tp - 1) // tp
    # One BF16 read and write per row, excluding any intermediates and cache.
    old, new = (4 * h * n * rows for rows in (t, local))
    traffic.append(dict(rows=t, local_rows=local, layers=n, width=h,
        E_logical_bytes=old, F_logical_bytes=new, saved_bytes=old-new,
        difference_at_peak_ms=(old-new)/4.8e9))
write("roofline.csv", traffic)

measured = []
for arm, result in (("B", b), ("E", e)):
    for r, point in zip(result["rungs"], result["frontier"]["points"], strict=True):
        measured.append(dict(arm=arm, users=r["concurrency"], first_p90_s=r["ttft_first_p90_s"],
                             later_p90_s=r["ttft_later_p90_s"], accept=r["acceptance"],
                             frontier=point["ratio"], e2e_tps=r["tok_s_per_user_e2e"],
                             raw_tok_gpu=r["tok_s_per_gpu"]))
write("judge.csv", measured)

shape = e["shape"]
curve = [(r["tok_s_per_user_e2e"], r["tok_s_per_gpu"]) for r in e["rungs"]]
modeled = []
for name, bandwidth, exposed, host_share in (("no_exposure", 4.8, 0, 0),
                                              ("partial", 3., .5, .25),
                                              ("full", 1.5, 1., 1.)):
    prompt_delta = exposed * sum(x["saved_bytes"] for x in traffic) / (bandwidth * 1e12)
    new_curve, cells = [], []
    for rung in e["rungs"]:
        users = rung["concurrency"]
        host = next(c for c in d_rows if int(c["users"]) == users and float(c["exposure"]) == 1.)
        host_us = sum(float(host[k]) for k in ("empty_poll_delta_us", "prepare_delta_us", "sampling_delta_us"))
        steps = shape["turns"] * (shape["output_mean"]-1) / rung["acceptance"]
        slot = shape["turns"] * shape["output_mean"] / rung["tok_s_per_user_e2e"]
        # Treat the first turns as serialized token work at capacity. Attribute
        # no extra norm savings to the shorter later turns. Queueing can differ.
        host_s = steps * host_us * host_share / 1e6
        gain = slot / (slot - users * prompt_delta - host_s)
        new_curve.append((rung["tok_s_per_user_e2e"] * gain, rung["tok_s_per_gpu"] * gain))
        cells.append(dict(scenario=name, users=users, effective_TB_s=bandwidth,
                          fraction_exposed=exposed, D_host_exposure=host_share,
                          norm_ms_per_prompt=1000 * prompt_delta, host_ms_per_slot=1000 * host_s))
    for cell, point in zip(cells, e["frontier"]["points"], strict=True):
        target = point["tok_s_per_user"]
        marginal = rate_at(new_curve, target) / rate_at(curve, target)
        cell["frontier_gain_pct"] = 100 * (marginal - 1)
        cell["F_ratio_scenario"] = point["ratio"] * marginal
    modeled.extend(cells)
    print(name, "geomean", geometric_mean(c["F_ratio_scenario"] for c in cells))
write("sensitivity.csv", modeled)
print("prompt",tokens,"layers",n,"width",h,"bytes saved",sum(x["saved_bytes"] for x in traffic))
