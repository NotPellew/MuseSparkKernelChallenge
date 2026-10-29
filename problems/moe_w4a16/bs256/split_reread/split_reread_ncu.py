#!/usr/bin/env python3
"""ncu driver: one profiled eager c1b launch (plain launch, okc_set_coop(0): grid = SMs, all resident) per extra-read
group, first seed of each group from h200/results/split_reread/split_reread.json. Run under ncu --profile-from-start off."""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from split_reread import BS, C1B, OUT, load, reference  # noqa: E402


def main():
    res = json.load(open(os.path.join(OUT, "split_reread.json")))
    first = {}
    for s in res["seeds"]:
        first.setdefault(s["extra"], s)
    mod = load()
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    sfx = state.get("sfx", ())
    ext = mod._ext(tuple(mod._main_defines(sfx)) + tuple(sfx))
    ext.okc_set_coop(0)
    G = state["grid"]
    for g, s in sorted(first.items()):
        d = reference.generate_input(BS, "ep8", seed=s["seed"], dist="normal", device="cuda")
        x = d["hidden_states"].contiguous()
        ids = d["topk_ids"].to(torch.int32).contiguous()
        tw = d["topk_weights"].to(torch.float32).contiguous()
        out = torch.empty((BS, 4096), dtype=torch.bfloat16, device="cuda")
        for _ in range(2):
            ext.okc_run(state["w"], state["scratch"], x, ids, tw, out, 0, 32, G)
        torch.cuda.synchronize()
        print(f"SRN profile extra {g} seed {s['seed']} experts {s['experts']} modeled MB {s['bytes_mb']}", flush=True)
        torch.cuda.profiler.start()
        ext.okc_run(state["w"], state["scratch"], x, ids, tw, out, 0, 32, G)
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    print("SRN_DONE", flush=True)


if __name__ == "__main__":
    main()
