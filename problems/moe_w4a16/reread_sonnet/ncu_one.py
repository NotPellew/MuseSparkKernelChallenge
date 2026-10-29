#!/usr/bin/env python3
"""ncu driver: one profiled eager launch (plain launch, okc_set_coop(0)) of a candidate's WGS main build per routing.
usage (under ncu --profile-from-start off): ncu_one.py cand.py bs:seed [bs:seed ...]"""
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reference  # noqa: E402


def main():
    path = os.path.abspath(sys.argv[1])
    spec = importlib.util.spec_from_file_location("ncu_cand", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    sfx = state.get("sfx", ())
    ext = mod._ext(tuple(mod._main_defines(sfx)) + tuple(sfx))
    ext.okc_set_coop(0)
    G = state["grid"]
    for tok in sys.argv[2:]:
        bs, sd = (int(v) for v in tok.split(":"))
        d = reference.generate_input(bs, "ep8", seed=sd, dist="normal", device="cuda")
        x = d["hidden_states"].contiguous()
        ids = d["topk_ids"].to(torch.int32).contiguous()
        tw = d["topk_weights"].to(torch.float32).contiguous()
        out = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
        for _ in range(2):
            ext.okc_run(state["w"], state["scratch"], x, ids, tw, out, 0, 32, G)
        torch.cuda.synchronize()
        print(f"SRN profile {os.path.basename(path)} bs{bs} seed {sd}", flush=True)
        torch.cuda.profiler.start()
        ext.okc_run(state["w"], state["scratch"], x, ids, tw, out, 0, 32, G)
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    print("SRN_DONE", flush=True)


if __name__ == "__main__":
    main()
