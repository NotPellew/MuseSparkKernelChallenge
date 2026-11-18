"""Extract scored revisions and model the proposed large-EXTEND sharding change."""
import csv
import hashlib
import json
import re
from pathlib import Path

E = Path(__file__).resolve().parents[1]
SERVING = E.parents[1]
RUNS = (
    ("v2c", "m0e_v2c_20261111", "8439879335a2402c"),
    ("v2d", "m0e_v2d_20261113", "d491aa678105471b"),
    ("v2e", "m0e_v2e_20261114", "b304bc7313624747"),
    ("v2g-r1", "m0e_v2g_20261116", "711ba70c366e4e05"),
    ("B", "m0e_v2i_20261118/B", "618b1e31014e4d87"),
)


def write(name, rows):
    with (E / "evidence" / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_runs():
    rows = []
    previous = {}
    workload = {}
    for version, directory, job in RUNS:
        folder = SERVING / directory
        path, = folder.glob(f"scored_run_{job}_*.json")
        item = json.loads(path.read_bytes())
        result = item["result"]
        assert item["id"] == job and item["mode"] == "run" and item["status"] == "done"
        assert result["passed"] and result["correctness"]["passed"]
        assert hashlib.sha256((folder / "patch.diff").read_bytes()).hexdigest() == result["patch"]["sha256"]
        launch = result["launch_settings"]
        assert not (result["flags"] or launch["launch_flags"] or launch["denied"] or launch["new_defaults"])
        identity = {key: result[key] for key in ("gpus", "image", "weights", "shape", "reps")}
        if not workload:
            workload = identity
        assert identity == workload
        assert result["gpus"] == 8 and result["frontier"]["paired_reps"] == result["reps"] == 3
        log = path.with_suffix(".log")
        lines = log.read_text().splitlines()
        assert job in lines[0] and any("startup log" in line for line in lines)
        sizes = {int(m.group(1)) for line in lines if
                 (m := re.search(r"\] max_total_num_tokens=(\d+), chunked_prefill_size=16384,", line))}
        capacity, = sizes
        settings = {o["setting"]: o["build"] for o in launch["derived"]}
        assert settings["max_total_num_tokens"] == capacity
        if version in ("v2g-r1", "B"):
            for rank in range(8):
                assert any(f"TP{rank} EP{rank}]" in line and "(62 layers, TP8" in line for line in lines)
        points = {entry["concurrency"]: entry for entry in result["frontier"]["points"]}
        assert set(points) == {1, 4, 16, 32}
        for rung in result["rungs"]:
            load = rung["concurrency"]
            first = rung["ttft_first_p90_s"]
            later = rung["ttft_later_p90_s"]
            old_first, old_later = previous.get(load, (None, None))
            rows.append(dict(
                version=version, load=load, first_p90_s=first, later_p90_s=later,
                first_saved_s="" if old_first is None else round(old_first - first, 3),
                first_saved_pct="" if old_first is None else round(100 * (1 - first/old_first), 3),
                later_saved_s="" if old_later is None else round(old_later - later, 3),
                score=result["frontier"]["score"], point_ratio=points[load]["ratio"], node=result["node"],
                job=job, capacity=capacity, prefill_graph_gb=settings["internal_states[0].memory_usage.graph.prefill"],
                memory_over_stock_gb=result["gpu_memory"]["over_stock_gb"],
                acceptance=rung["acceptance"], cache_hit=rung["cache_hit"], spread=rung["spread"],
                stock_point_toks_gpu_s=points[load]["stock_tok_s_per_gpu"],
                prefill_kl=result["correctness"]["prefill_kl_mean"],
                result=str(path.relative_to(SERVING)), log=str(log.relative_to(SERVING)),
            ))
            previous[load] = (first, later)
    return rows, workload["shape"]["first_turn"]


def kernel_board():
    profiles = (SERVING.parent / "problems/prefill_layer/profiles" /
                "cand_f1_nw.f389dcd49df14791.txt").read_text()
    rows = []
    for profile in (4, 5, 6, 7):
        section = profiles.split(f"\nprofile {profile}: ", 1)[1].split("\nprofile ", 1)[0]
        prefix = int(re.search(r"ctx=(\d+)", section).group(1))
        kind = re.search(r"layer=(\w+)", section).group(1)
        for name, marker in (("attention", "flash::enable_sm90"), ("both boundaries", "_boundary_kernel")):
            line, = [x for x in section.splitlines() if marker in x]
            duration_us = float(re.search(r"(\d+\.\d+) µs", line).group(1))
            rows.append(dict(kind=kind, prefix=prefix, rows=16384, category=name, gpu_us=duration_us,
                             calls=int(line.split()[-1]), profile=profile))
    return rows


def budgets(prompt):
    ref = SERVING / "tools/tiny_muse_297e54fd/ref"
    target = json.loads(next(ref.glob("meta*NVFP4_config.json")).read_bytes())["text_config"]
    draft = json.loads(next(ref.glob("Radix*config.json")).read_bytes())
    layers = target["num_hidden_layers"]
    width = target["hidden_size"]
    pooled = target["moe_hidden_size"]
    experts = target["num_local_experts"]
    taps = len(draft["dflash_config"]["target_layer_ids"])
    tp = 8
    assert (layers, width, pooled, experts, taps) == (62, 8192, 4096, 256, 5)
    assert set(target["mlp_layer_types"]) == {"sparse"}
    saved = []
    chunks = [min(16384, prompt-p) for p in range(0, prompt, 16384)]
    for start, tokens in zip(range(0, prompt, 16384), chunks, strict=True):
        assert tokens >= 4096
        padded = (tokens + tp - 1) // tp * tp
        # Bytes sent per rank for a ring-equivalent AG or RS. A ring AR has both.
        def sent(cols, elem):
            return padded * cols * elem * (tp-1) // tp

        wide = sent(width, 2)
        narrow = sent(pooled, 2)
        compares = [
            ("O reduction", "fabric_B", layers*2*wide, layers*wide),
            ("pool gather + expert sum scatter", "fabric_B", layers*2*narrow, layers*2*narrow),
            ("unpool output or next attention input", "fabric_B", layers*wide, layers*wide),
            ("full BF16 router input gather", "fabric_B", 0, layers*wide),
            ("draft taps and final output", "fabric_B", 0, (1+taps)*wide),
            ("TP collectives", "calls", layers*4, layers*5+1+int(taps > 0)),
            # Two BF16 branch reads/writes and two FP32 stream reads/writes; count each
            # fused boundary once, leaving out the last layer's unfused FFN and embed.
            ("fused boundaries only", "logical_operand_B", (2*layers-1)*12*tokens*width,
             (2*layers-1)*12*(padded//tp)*width),
            ("router hi and lo GEMM", "FLOP", layers*4*tokens*width*experts,
             layers*4*tokens*width*experts),
        ]
        for category, unit, b, e in compares:
            saved.append(dict(prefix=start, rows=tokens, category=category, unit=unit, B=b,
                              E=e, B_minus_E=b-e))
    return saved


if __name__ == "__main__":
    scores, length = read_runs()
    write("ablation.csv", scores)
    write("ablation.proxy.csv", kernel_board())
    work = budgets(length)
    write("ablation.work.csv", work)
    for unit in ("fabric_B", "calls", "logical_operand_B", "FLOP"):
        subset = [r for r in work if r["unit"] == unit]
        print(unit, *(sum(r[key] for r in subset) for key in ("B", "E", "B_minus_E")))
