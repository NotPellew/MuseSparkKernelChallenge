"""Shared helpers of the tests: shape lists in the judge's syntax, input cloning / refilling, the stand-in fallback.

The tests (and only the tests) import the problem's reference.py / checks.py (problems/attention_decode); the kernel package
(muse_attn) never does.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True  # never write .pyc files into problems/ (reference.py and the board file are imported from there)

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)                       # dev/upstream/attention_decode
REPO = os.path.abspath(os.path.join(PKG, "..", "..", ".."))
PROBLEM = os.path.join(REPO, "problems", "attention_decode")
for p in (PKG, PROBLEM):
    if p not in sys.path:
        sys.path.insert(0, p)
import reference  # noqa: E402  (test-only import)

# The 16 judge tests of TASK.md.
TESTS = """batch 1, ctx 10, heads tp8, layer sliding
batch 3, ctx 2047, heads tp8, layer sliding
batch 5, ctx 5000, heads tp8, layer sliding, q_len 8, spread mixed, page 1
batch 4, ctx 3000, heads tp8, layer full
batch 8, ctx 8192, heads dp, layer full, spread mixed
batch 2, ctx 100000, heads tp8, layer full, q_len 8, page 1
batch 4, ctx 6000, heads tp8, layer sliding, dist edges, page 1
batch 4, ctx 6000, heads tp8, layer full, q_len 8, dist edges
batch 1, ctx 1048576, heads tp8, layer full, q_len 8
batch 3, ctx 4000, heads tp8, layer sliding, q_len 8, page 1, kv_scale 0.015625
batch 2, ctx 9000, heads tp8, layer full, kv_scale 0.015625
batch 4, ctx 80000, heads tp8, layer full, spread mixed, dist soft
batch 4, ctx 6000, heads tp8, layer sliding, q_len 8, dist soft, page 1
batch 2, ctx 20000, heads dp, layer full, q_len 8, dist soft
batch 4, ctx 80000, heads tp8, layer full, spread mixed, dist coherent, page 1
batch 2, ctx 20000, heads dp, layer full, q_len 8, dist coherent""".splitlines()

# The 12 scored shapes (TASK.md).
SCORED = []
for _b in (1, 16, 32):
    for _l in (1, 8):
        for _layer, _dist in (("sliding", "soft"), ("full", "coherent")):
            _s = f"batch {_b}, ctx 80000, heads tp8, layer {_layer}, page 1"
            if _b > 1:
                _s += ", spread agentic"
            if _l > 1:
                _s += f", q_len {_l}"
            SCORED.append(_s + f", dist {_dist}")

# One shape per route / launch variant of muse_attn.routing (tuned table, heuristics, fall-backs) and the nearby classes the
# final review may rerun: other batches, contexts, page sizes, kv scales, q_lens, length spreads.
ROUTES = """batch 2, ctx 120000, heads tp8, layer full, page 1, q_len 8, dist soft
batch 3, ctx 70000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist soft
batch 4, ctx 30000, heads tp8, layer full, page 64, q_len 8, spread mixed, dist soft
batch 5, ctx 100, heads tp8, layer full, page 1, q_len 8, dist soft
batch 8, ctx 20000, heads tp8, layer full, page 16, q_len 5, spread mixed, dist soft, kv_scale 0.015625
batch 16, ctx 16600, heads tp8, layer full, page 1, q_len 8, spread mixed, dist soft
batch 24, ctx 60000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist soft
batch 32, ctx 62000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist edges
batch 33, ctx 20000, heads tp8, layer full, page 1, q_len 8, spread agentic, dist soft
batch 1, ctx 1000, heads tp8, layer full, page 64, q_len 3, dist edges
batch 8, ctx 80000, heads tp8, layer full, page 1, spread agentic, dist coherent
batch 3, ctx 9000, heads tp8, layer full, page 16, spread mixed, kv_scale 0.015625
batch 1, ctx 66392, heads tp8, layer full, page 1, dist soft
batch 2, ctx 3000, heads tp8, layer sliding, page 1, q_len 8, dist edges
batch 6, ctx 3000, heads tp8, layer sliding, page 1, q_len 6, dist soft
batch 12, ctx 80000, heads tp8, layer sliding, page 1, q_len 8, spread agentic, dist soft
batch 15, ctx 80000, heads tp8, layer sliding, page 1, q_len 8, spread agentic, dist soft
batch 16, ctx 80000, heads tp8, layer sliding, page 64, q_len 8, spread agentic, dist edges, kv_scale 0.015625
batch 17, ctx 50000, heads tp8, layer sliding, page 1, q_len 8, spread agentic, dist coherent
batch 20, ctx 3000, heads tp8, layer sliding, page 16, q_len 5, spread mixed, dist edges
batch 24, ctx 20000, heads tp8, layer sliding, page 16, q_len 5, spread mixed, dist soft
batch 40, ctx 70000, heads tp8, layer sliding, page 1, q_len 8, spread agentic, dist edges, kv_scale 0.015625
batch 41, ctx 20000, heads tp8, layer sliding, page 1, q_len 8, spread agentic, dist soft
batch 1, ctx 2041, heads tp8, layer sliding, page 1, q_len 8, dist edges
batch 1, ctx 100, heads tp8, layer sliding, page 1, dist soft
batch 4, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft
batch 8, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft
batch 24, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft
batch 48, ctx 40000, heads tp8, layer sliding, page 1, spread agentic, dist soft
batch 1, ctx 62000, heads tp8, layer full, page 1, dist soft
batch 1, ctx 30000, heads tp8, layer full, page 16, dist soft
batch 16, ctx 30000, heads tp8, layer full, page 64, spread agentic, dist soft, kv_scale 0.015625
batch 48, ctx 40000, heads tp8, layer full, page 1, spread agentic, dist soft
batch 16, ctx 2000, heads tp8, layer full, page 1, spread mixed, dist soft
batch 3, ctx 70000, heads dp, layer full, page 1, dist soft""".splitlines()

INT_KEYS = {"batch", "ctx", "q_len", "page"}


def parse(shape: str) -> dict:
    kw = {}
    for part in shape.split(","):
        k, v = part.strip().split(" ", 1)
        kw[k] = int(v) if k in INT_KEYS else (float(v) if k == "kv_scale" else v)
    return kw


def make(shape: str, seed: int = 1234):
    kw = parse(shape)
    return reference.generate_input(seed=seed, **kw)


def clone(data):
    return {k: (v.clone() if isinstance(v, torch.Tensor) else (dict(v) if isinstance(v, dict) else v)) for k, v in data.items()}


def refill(dst, src):
    """Copy a fresh draw into the buffers of `dst` (same shapes): what the judge does between graph replays."""
    for k, v in src.items():
        if isinstance(v, torch.Tensor) and k != "scheduler_metadata":
            dst[k].copy_(v)


def reference_fallback(data):
    """Stand-in for SGLang's FA3 path in the tests (SGLang is not installed here): the reference math, which also stores
    the step's new K / V rows into the cache like the real path does. NOT used by the package itself."""
    cfg = data["config"]
    out, k_new, v_new = reference.ref_kernel(data)
    hkv = cfg["num_kv_heads"]
    slots = data["cache_loc"].long()
    data["k_cache"].view(-1, hkv, 64)[slots] = k_new.reshape(-1, hkv, 64)
    data["v_cache"].view(-1, hkv, 64)[slots] = v_new.reshape(-1, hkv, 64)
    return out.to(torch.bfloat16)


def check(data, out):
    raw = reference.collect(data, out)
    return reference.check_implementation(data, raw)
