#!/usr/bin/env python3
import importlib.util
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import reference

SEED = 263001


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    data = reference.generate_input(256, "ep8", seed=SEED, dist="normal", device="cuda")
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    counts = torch.bincount(ids[(ids >= 0) & (ids < 32)].long(), minlength=32)
    extra = int(((counts + 63) // 64 - 1).clamp(min=0).sum())
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    for label, path in (("c1b", HERE.parent / "unitready/cand_push_c1b.py",), ("rr", HERE / "cand_rr.py")):
        mod = load(path, "rr_ncu_" + label)
        state = mod.prepare({k: v.clone() for k, v in weights.items()})
        sfx = state.get("sfx", ())
        ext = mod._ext(tuple(mod._main_defines(sfx)) + tuple(sfx))
        ext.okc_set_coop(0)
        grid = state["grid"]
        out = torch.empty((256, 4096), dtype=torch.bfloat16, device="cuda")
        for _ in range(2):
            ext.okc_run(state["w"], state["scratch"], x, ids, tw, out, 0, 32, grid)
        torch.cuda.synchronize()
        print(f"RR_NCU arm {label} seed {SEED} extra {extra}", flush=True)
        torch.cuda.profiler.start()
        ext.okc_run(state["w"], state["scratch"], x, ids, tw, out, 0, 32, grid)
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        del state, out, mod
        torch.cuda.empty_cache()
    print("RR_NCU_DONE", flush=True)


if __name__ == "__main__":
    main()
