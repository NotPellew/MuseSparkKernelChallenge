#!/usr/bin/env python3
"""Numeric gate and changing-input soak for prefill hard1.

The five TASK.md tests stop at q_len 4096. boundary_rc MODE 1+2 runs only when
T >= BND_RC_MIN_T (8192). This checks the timed token counts 3012 and 16384,
full and sliding, against reference.py, on the base file and on hard1.

  python3 -u problems/prefill_layer/rebase/vj_bigcheck.py numeric
  python3 -u problems/prefill_layer/rebase/vj_bigcheck.py soak
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.dirname(HERE)
sys.path.insert(0, PROB)
import dev_harness as H  # noqa: E402
import reference  # noqa: E402

BASE = os.path.join(HERE, "cand_vj_base.py")
HARD = os.path.join(HERE, "cand_vj_hard1.py")
CACHE = "/tmp/prefill_ls_cache.json"

# 3012 stays under BND_RC_MIN_T. 16384 takes boundary_rc MODE 1 then MODE 2.
NUMERIC = [
    ("t3012_full_80k", dict(batch=1, ctx=80000, layer="full", q_len=3012, page=1, dist="soft")),
    ("t3012_slide_80k", dict(batch=1, ctx=80000, layer="sliding", q_len=3012, page=1, dist="soft")),
    ("t16384_full_c0", dict(batch=1, ctx=0, layer="full", q_len=16384, page=1, dist="soft")),
    ("t16384_slide_32k", dict(batch=1, ctx=32768, layer="sliding", q_len=16384, page=1, dist="soft")),
    ("t16384_full_32k", dict(batch=1, ctx=32768, layer="full", q_len=16384, page=1, dist="soft")),
    ("t16384_full_64k", dict(batch=1, ctx=65536, layer="full", q_len=16384, page=1, dist="soft")),
]

SOAK = [
    dict(batch=1, ctx=4096, layer="sliding", q_len=753, page=1, dist="soft"),
    dict(batch=1, ctx=3000, layer="full", q_len=753, page=1, dist="soft"),
    dict(batch=1, ctx=256, layer="full", q_len=128, page=64, dist="outliers"),
]
SOAK_SEEDS = (4242, 7100, 7101, 7102)


def local_start(case, weights):
    key = json.dumps(case, sort_keys=True)
    cache = {}
    if os.path.exists(CACHE):
        try:
            cache = json.loads(open(CACHE, encoding="utf-8").read())
        except json.JSONDecodeError:
            cache = {}
    if key not in cache:
        cache[key] = int(reference.case_fields(case, weights)["local_start"])
        tmp = CACHE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cache, f)
        os.replace(tmp, CACHE)
        print(f"LS {key} {cache[key]}", flush=True)
    return cache[key]


def make(case, weights, seed):
    seeded = {**case, "seed": seed}
    seeded["local_start"] = local_start(seeded, weights)
    return reference.generate_input(**seeded)


def rc_on(mod, tokens):
    return bool(tokens >= mod.BND_CUDA_MIN and mod.BND_RECOMPUTE and tokens >= mod.BND_RC_MIN_T)


def run_one(mod, label, case, weights, seed):
    t0 = time.time()
    data = make(case, weights, seed)
    raw = mod.kernel_fn(data, mod_state[label])
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(data, reference.collect(data, raw), weights)
    dt = time.time() - t0
    tokens = case["q_len"] * case["batch"]
    line = msg.split("\n")[0][:220]
    print(
        f"NUM {label} {case.get('name', '')} seed={seed} T={tokens} ctx={case['ctx']} "
        f"{case['layer']} page={case.get('page', 1)} boundary_rc={int(rc_on(mod, tokens))} "
        f"ok={ok} {dt:.1f}s {line}",
        flush=True,
    )
    return ok


mod_state = {}


def prepare(path, label, weights):
    t0 = time.time()
    mod = H.load_module(path)
    mod_state[label] = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    print(f"PREPARE {label} {time.time() - t0:.1f}s attn={mod_state[label].get('attn_choice')}", flush=True)
    return mod


def numeric():
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    base = prepare(BASE, "base", weights)
    hard = prepare(HARD, "hard1", weights)
    bad = 0
    for name, case in NUMERIC:
        case = {**case, "name": name}
        for label, mod in (("base", base), ("hard1", hard)):
            try:
                ok = run_one(mod, label, case, weights, 4242)
            except Exception as exc:
                ok = False
                print(f"NUM {label} {name} EXC {type(exc).__name__}: {exc}", flush=True)
            if not ok:
                bad += 1
        torch.cuda.empty_cache()
    print(f"NUMERIC_FAILS {bad}", flush=True)
    return bad


def soak():
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    hard = prepare(HARD, "hard1", weights)
    bad = 0
    for case in SOAK:
        for seed in SOAK_SEEDS:
            try:
                ok = run_one(hard, "hard1", case, weights, seed)
            except Exception as exc:
                ok = False
                print(f"NUM hard1 soak seed={seed} EXC {type(exc).__name__}: {exc}", flush=True)
            if not ok:
                bad += 1
        torch.cuda.empty_cache()
    print(f"SOAK_FAILS {bad}", flush=True)
    return bad


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("numeric", "soak"):
        raise SystemExit("usage: vj_bigcheck.py numeric|soak")
    fails = numeric() if sys.argv[1] == "numeric" else soak()
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
