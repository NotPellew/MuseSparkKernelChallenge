"""Shared setup for the bs256 tensor-issue probe (H200). Loads probe_h5.py, prepares the WGS state once, builds the arms."""
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROB)
import reference  # noqa: E402

ARMS = {  # name -> extra defines on the WGS main build
    "base": (),
    "stream": ("-DOKC_WGSX=1",),   # no wgmma; the dequant is dead code: stream + loads + syncs
    "alu": ("-DOKC_PRB=1",),       # no wgmma, dequant alive
    "mma": ("-DOKC_PRB=2",),       # no dequant, wgmma on raw words
    "skip": ("-DOKC_PRB=3",),      # phases skipped: route, gather, barrier, final
}


def load_probe():
    spec = importlib.util.spec_from_file_location("moe_probe_h5", os.path.join(HERE, "probe_h5.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.TINY_DEFINES = mod.TINY2_DEFINES = mod.MID_DEFINES = ()  # WGS only (every probe case has M >= 24)
    return mod


def arm_ext(mod, state, arm):
    sfx = state.get("sfx", ())
    assert sfx, "probe needs the PRMT (WGS) build"
    return mod._ext(tuple(mod.MAIN_DEFINES) + ARMS[arm] + tuple(sfx))


def synthetic(n, seed=11):
    """24 local experts with exactly n tokens each: bs = 3n, token group g = t // n routes to experts 8g .. 8g + 7."""
    bs = 3 * n
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((bs, 4096), generator=g, device="cuda").to(torch.bfloat16)
    ids = torch.tensor([[8 * (t // n) + k for k in range(8)] for t in range(bs)], dtype=torch.int32, device="cuda")
    w = torch.full((bs, 8), 0.125, dtype=torch.float32, device="cuda")
    return {"hidden_states": x, "topk_ids": ids, "topk_weights": w,
            "config": {"bs": bs, "d_hidden": 4096, "d_expert": 4096, "n_experts": 256, "local_start": 0,
                       "local_count": 32, "top_k": 8, "sharding": "ep8"}}


def cases():
    out = [(f"N{n} (24 experts x {n} tok, bs {3 * n})", synthetic(n)) for n in (8, 16, 32, 64)]
    for bs in (128, 256):
        out.append((f"judge-like bs{bs}", reference.generate_input(bs, "ep8", seed=4242 + bs, dist="normal", device="cuda")))
    return out


def job_stats(data, G):
    ids = data["topk_ids"]
    c = torch.bincount(ids[(ids >= 0) & (ids < 32)].long(), minlength=32).tolist()
    jobs = []
    for x in c:
        while x > 0:
            jobs.append(min(64, x))
            x -= 64
    npad = [((j + 7) // 8) * 8 for j in jobs]
    return {"experts": sum(1 for x in c if x), "jobs": len(jobs), "stages_per_cta": len(jobs) * 768 / G,
            "npad_mean": sum(npad) / max(1, len(npad)), "npad_max": max(npad) if npad else 0,
            "tensor_us_ideal": 2.0 * sum(npad) * 3 * 4096 * 4096 / 989e12 * 1e6}


def run_args(mod, state, data):
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((x.shape[0], 4096), dtype=torch.bfloat16, device="cuda")
    return x, ids, tw, out
