#!/usr/bin/env python3
"""Cold-L2 CUDA-graph screen of decode's flat-q8 build flags; no queue or okc calls.

GO requires: reference checks pass; base2/base within 1%; `both` >= 2% faster on
both scored shapes; and `both` no more than 2% above the fullq8 hard3 anchors.
FLAG_ONLY means the win is real but those anchors did not reproduce: take only the
flag change to a full-layer A/B, not the multi-day load-path work. Anything else
is NO-GO. A failed A/A control makes the measurement invalid, not the candidate.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import statistics as stats
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CANDIDATE = ROOT / "problems/decode_layer/stack/cand_stack8d.py"
sys.path[:0] = [str(ROOT / "h200"), str(ROOT / "problems/attention_decode")]

SHAPES = [
    "batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent",
    "batch 32, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent",
]
ANCHORS_US = [98.192, 181.520]
CURRENT = ["-DOKC_QDIRECT=0", "-DOKC_PK2=0", "-DOKC_W0ENABLE=1"]
ARMS = {
    "base": CURRENT,
    "base2": CURRENT,
    "pk2": ["-DOKC_QDIRECT=0", "-DOKC_PK2=1", "-DOKC_W0ENABLE=1"],
    "now0": ["-DOKC_QDIRECT=0", "-DOKC_PK2=0", "-DOKC_W0ENABLE=0"],
    "both": ["-DOKC_QDIRECT=0", "-DOKC_PK2=1", "-DOKC_W0ENABLE=0"],
}


def load_candidate():
    spec = importlib.util.spec_from_file_location("attn_full_stack8d", CANDIDATE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(mod, arm, flags):
    import torch
    from torch.utils.cpp_extension import load_inline

    major, _ = torch.cuda.get_device_capability()
    if major != 9:
        raise RuntimeError("this probe requires sm_90a")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    digest = hashlib.sha256((arm + mod.ATT7_CUDA_SRC).encode()).hexdigest()[:10]
    return load_inline(
        name=f"af_{arm}_{digest}_90a",
        cpp_sources=mod.ATT7_CPP_SRC,
        cuda_sources=mod.ATT7_CUDA_SRC,
        functions=["run"],
        extra_cuda_cflags=[*flags, "-O3", "-DOKC_SM90=1", "--expt-relaxed-constexpr"],
        verbose=False,
    )


def main(reps):
    import harness_ad as H
    import reference
    import replica_core as rc
    import torch

    mod = load_candidate()
    names = list(ARMS)
    mods = {name: build(mod, name, ARMS[name]) for name in names}
    timer = rc.Timer(flush_mb=512, gate_us=300)
    overhead_ns = timer.overhead(reps=20)["overhead_ns"]
    result = {"overhead_ns": overhead_ns, "shapes": {}}
    for si, shape in enumerate(SHAPES):
        data, graphs, outs = {}, {}, {}
        for name in names:
            data[name] = reference.generate_input(seed=7310 + si, **H.parse(shape))
            graphs[name], outs[name] = rc.capture(
                lambda name=name: mod._launch7(data[name], _mod=mods[name], pdl=False)
            )
            graphs[name].replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(
                data[name], reference.collect(data[name], outs[name])
            )
            print(f"REF {name} b{(16, 32)[si]} ok={ok} {msg[:100]}", flush=True)
            if not ok:
                raise SystemExit(f"reference failed: {name}")
        times = {name: [] for name in names}
        for rep in range(reps):
            k = rep % len(names)
            order = names[k:] + names[:k]
            if rep % 2:
                order = order[::-1]
            for name in order:
                net_ns = timer.time_graph(graphs[name]) - overhead_ns
                if net_ns <= 0:
                    raise RuntimeError("nonpositive net replay time")
                times[name].append(net_ns / 1000)
        med = {name: stats.median(values) for name, values in times.items()}
        ratios = {
            name: stats.median(b / a for a, b in zip(times["base"], times[name]))
            for name in names
        }
        print(f"SHAPE b{(16, 32)[si]} " + " ".join(
            f"{name}={med[name]:.3f}us ratio={ratios[name]:.5f}" for name in names
        ), flush=True)
        result["shapes"][f"b{(16, 32)[si]}"] = {
            "times_us": times, "median_us": med, "ratio_to_base": ratios,
        }
        del data, graphs, outs
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    aa_ok = all(abs(s["ratio_to_base"]["base2"] - 1) <= 0.01 for s in result["shapes"].values())
    flag_win = all(s["ratio_to_base"]["both"] <= 0.98 for s in result["shapes"].values())
    anchor_ok = all(
        s["median_us"]["both"] <= 1.02 * anchor
        for s, anchor in zip(result["shapes"].values(), ANCHORS_US)
    )
    if not aa_ok:
        verdict = "PROBE_INVALID_AA"
    elif flag_win and anchor_ok:
        verdict = "PROBE_GO"
    elif flag_win:
        verdict = "PROBE_FLAG_ONLY"
    else:
        verdict = "PROBE_NO_GO"
    result["verdict"] = verdict
    result["criteria"] = {
        "aa_fraction": 0.01, "win_fraction_each_shape": 0.02, "anchor_fraction": 0.02,
        "anchors_us": ANCHORS_US,
    }
    dst = HERE / "probe_flags.json"
    dst.write_text(json.dumps(result, indent=1))
    print(verdict, dst, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=24)
    args = parser.parse_args()
    if args.reps < 12 or args.reps % 2:
        raise SystemExit("use an even --reps >= 12")
    main(args.reps)
