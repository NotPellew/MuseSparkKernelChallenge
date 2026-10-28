#!/usr/bin/env python3
"""Screen decode-MoE variants on saved exact decode routing tensors (lab only)."""
import argparse
import hashlib
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
LAYER = os.path.join(REPO, "problems", "decode_layer")
sys.path.insert(0, LAYER)
sys.path.insert(0, HERE)
import local_check as lc  # noqa: E402
import reference  # noqa: E402
from matched_lab import capture, kernel_record, load  # noqa: E402

BASE = os.path.join(LAYER, "rebase", "cand_vj_np2c.py")


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def prepare_moe(mod, weights):
    dev = torch.device("cuda")
    st = {"qkv": weights["qkv_gate"], "nsm": torch.cuda.get_device_properties(dev).multi_processor_count}
    mod._MA_SFX = mod._MA_SFX_IF_PRMT if mod._ma_scales_prmt_exact(weights["w13_sf"], weights["w2_sf"]) else ()
    mod._moe(256)
    mod._ma_prepare(weights, st)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="*")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--indices", default="4,5,8,9,10,11")
    ap.add_argument("--profiles", type=int, default=9)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "screen.json"))
    args = ap.parse_args()
    paths = [args.base] + args.variants
    names = [os.path.basename(p)[:-3] for p in paths]
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    mods, states = {}, {}
    for name, path in zip(names, paths):
        print("PREPARE", name, flush=True)
        mod = load(path, "moegap_" + name)
        mods[name] = mod
        states[name] = prepare_moe(mod, weights)
    torch.cuda.synchronize()
    flush = torch.ones(64 * 1024, 1024, device="cuda")
    sink = torch.empty(1024, device="cuda")
    indices = [int(v) for v in args.indices.split(",")]
    result = {"paths": dict(zip(names, paths)), "md5": {n: md5(p) for n, p in zip(names, paths)},
              "profiles": args.profiles, "shapes": []}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    for i in indices:
        exact = torch.load(os.path.join(HERE, "results", f"exact_{i}.pt"), map_location="cuda")
        T = exact["x"].shape[0]
        graphs, outputs = {}, {}
        for name, path in zip(names, paths):
            mod, st = mods[name], states[name]
            ext = mod._moe(T)
            ext.okc_set_pdl(0)
            ext.okc_set_coop(1)

            def fn(mod=mod, st=st, ext=ext):
                out = torch.empty((T, 4096), dtype=torch.bfloat16, device="cuda")
                ext.okc_run(st["ma_w"], st["ma_scratch"], exact["x"], exact["ids"], exact["tw"], out,
                            0, 32, st["nsm"])
                return out

            graphs[name], outputs[name] = capture(fn)
        torch.cuda.synchronize()
        ref = outputs[names[0]].clone()
        row = {"i": i, "T": T, "variants": {}, "rel_vs_base": {}}
        for name in names[1:]:
            row["rel_vs_base"][name] = float((outputs[name].float() - ref.float()).norm() /
                                               ref.float().norm().clamp_min(1e-30))
        records = {name: [] for name in names}
        for rep in range(args.profiles):
            order = names if rep % 2 == 0 else list(reversed(names))
            for name in order:
                records[name].append(kernel_record(graphs[name], flush, sink))
        for name in names:
            ds = [r["duration_ns"] / 1000.0 for r in records[name]]
            row["variants"][name] = {"moe_us": statistics.median(ds), "min_us": min(ds), "max_us": max(ds)}
        base_us = row["variants"][names[0]]["moe_us"]
        print(f"SHAPE {i} T={T} base={base_us:.3f}us " +
              " ".join(f"{n}={row['variants'][n]['moe_us']:.3f} ({row['variants'][n]['moe_us'] / base_us:.4f})"
                       for n in names[1:]), flush=True)
        print("  rel", row["rel_vs_base"], flush=True)
        result["shapes"].append(row)
        json.dump(result, open(args.out, "w"), indent=1)
        del graphs, outputs, ref, exact
        torch.cuda.empty_cache()
    print("SCREEN_DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
