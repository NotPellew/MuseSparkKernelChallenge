"""Shared helpers of the tests: the 32-expert weight bank, routings (judge-like and adversarial), the judge's check.

The tests (and only the tests) import the problem's reference.py / checks.py / nvfp4.py (problems/moe_w4a16); the kernel package
(muse_moe) never does.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True  # never write .pyc files into problems/ (reference.py and the board file are imported from there)

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)                       # dev/upstream/moe_w4a16
REPO = os.path.abspath(os.path.join(PKG, "..", "..", ".."))
PROBLEM = os.path.join(REPO, "problems", "moe_w4a16")
for p in (PKG, PROBLEM):
    if p not in sys.path:
        sys.path.insert(0, p)
import reference  # noqa: E402  (test-only import)

BOARD = os.path.join(PROBLEM, "cand_r18_fb.py")

# The 5 judge tests and the 6 scored shapes of TASK.md: (bs, dist)
TESTS = [(4, "normal"), (33, "normal"), (257, "normal"), (128, "skewed"), (1, "normal")]
SCORED = [(1, "normal"), (16, "normal"), (32, "normal"), (8, "normal"), (128, "normal"), (256, "normal")]
# one size on each side of every dispatch boundary (README section 4) and inside every bucket, both distributions
BOUNDARY = [2, 3, 5, 6, 11, 12, 22, 23, 31, 32, 33, 47, 48, 64, 65, 96, 127, 129, 181, 182, 200, 362, 363, 512, 724, 725, 1024, 1100]


def local_weights(n_experts: int = 32, seed: int = reference.WEIGHTS_SEED):
    """The judge's weight generator for n_experts local experts (reference.N_EXPERTS patched during generate_weights only, so the
    bank fits next to other jobs on the shared GPU). Routing still draws from 256 experts and the ep8/busiest rotation maps the
    busiest GPU's experts to 0-31, which is all ep8 reads."""
    saved = reference.N_EXPERTS
    reference.N_EXPERTS = n_experts
    try:
        return reference.generate_weights(seed)
    finally:
        reference.N_EXPERTS = saved


def moe_weights(w, local_start: int = 0, count: int = 32):
    from muse_moe import MoeWeights
    s = slice(local_start, local_start + count)
    return MoeWeights.from_nvfp4(w["w13"][s].contiguous(), w["w13_sf"][s].contiguous(), w["w13_gs"][s].contiguous(),
                                 w["w2"][s].contiguous(), w["w2_sf"][s].contiguous(), w["w2_gs"][s].contiguous(),
                                 w["post_norm_w"], local_start=local_start)


def make_input(bs: int, dist: str, seed: int):
    """normal / skewed: reference.generate_input (ep8, busiest rank). Adversarial routings (all local pairs on experts 0-31):
    hot1 (every token on expert 0), hot4 (experts 0-3), all8 (experts 0-7), sparse1 (one local pair), nolocal (none: output must be
    exactly zero), dup (a duplicated local expert inside one token)."""
    if dist in ("normal", "skewed"):
        return reference.generate_input(bs, "ep8", seed=seed, dist=dist)
    d = reference.generate_input(bs, "ep8", seed=seed, dist="normal")
    g = torch.Generator(device="cuda").manual_seed(seed)
    nl = torch.rand((bs, 224), generator=g, device="cuda").argsort(dim=1)[:, :8].to(torch.int32) + 32   # non-local distinct ids
    ids = nl.clone()
    if dist == "hot1":
        ids[:, 0] = 0
    elif dist == "hot4":
        ids[:, :4] = torch.arange(4, device="cuda", dtype=torch.int32)
    elif dist == "all8":
        ids[:, :] = torch.arange(8, device="cuda", dtype=torch.int32)
    elif dist == "sparse1":
        ids[bs // 2, 0] = 5
    elif dist == "nolocal":
        pass
    elif dist == "dup":
        loc = torch.randint(0, 32, (bs,), generator=g, device="cuda", dtype=torch.int32)
        ids[:, 0] = loc
        ids[:, 1] = loc
        ids[:, 2] = (loc + 7) % 32
    else:
        raise ValueError(dist)
    perm = torch.rand((bs, 8), generator=g, device="cuda").argsort(dim=1)   # local slots anywhere in the 8
    d["topk_ids"] = torch.gather(ids, 1, perm).contiguous()
    w = torch.rand((bs, 8), generator=g, device="cuda") + 0.05
    d["topk_weights"] = (w / w.sum(-1, keepdim=True)).float().contiguous()
    return d


def judge_check(data, out, weights):
    """The judge's check (reference.check_implementation); the nolocal routing has no reference (exact zeros are required)."""
    if not bool(((data["topk_ids"] >= 0) & (data["topk_ids"] < 32)).any()):
        ok = bool((out == 0).all()) and tuple(out.shape) == (data["hidden_states"].shape[0], 4096)
        return ok, "nolocal: exact zeros" if ok else "nolocal: nonzero output"
    return reference.check_implementation(data, out, weights)


def flush_l2():
    """Read a buffer larger than L2 (the judge starts every timed replay with a cold L2)."""
    buf = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda")
    buf.neg_()
    return buf


def run_case(moe, weights, bs, dist, seed, replays=3, graph=True):
    """One shape: an eager call, then (graph=True) the call captured once in a CUDA graph and replayed on `replays` fresh draws of
    the input (new hidden states / routing copied into the captured buffers) after a cold-L2 read, each reference-checked, with the
    counters (workspace.rdy) required to be zero after every call. Returns (ok, message, worst)."""
    d = make_input(bs, dist, seed)
    ok, msg = True, []
    out = moe(d["hidden_states"], d["topk_ids"], d["topk_weights"])
    torch.cuda.synchronize()
    good, m = judge_check(d, out, weights)
    ok &= good
    msg.append(f"eager {m}")
    if int(moe.ws.rdy.abs().sum()) != 0:
        ok = False
        msg.append("COUNTERS NOT ZERO after eager call")
        moe.ws.reset()
    if graph:
        x, ids, tw = d["hidden_states"].clone(), d["topk_ids"].clone(), d["topk_weights"].clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            moe(x, ids, tw)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            o = moe(x, ids, tw)
        for r in range(replays):
            d2 = make_input(bs, dist, seed + 1000 * (r + 1))
            x.copy_(d2["hidden_states"]); ids.copy_(d2["topk_ids"]); tw.copy_(d2["topk_weights"])
            _keep = flush_l2()
            g.replay()
            torch.cuda.synchronize()
            good, m = judge_check(d2, o.clone(), weights)
            ok &= good
            if not good:
                msg.append(f"replay{r} FAIL {m}")
            if int(moe.ws.rdy.abs().sum()) != 0:
                ok = False
                msg.append(f"COUNTERS NOT ZERO after replay{r}")
                moe.ws.reset()
        msg.append(f"{replays} graph replays")
        del g
    return ok, "; ".join(msg)


# ------------------------------------------------------------------------------------------------ board <-> package variant mapping
import ast as _ast
import re as _re


def ext_variants():
    """The package's instantiated kernels, parsed from csrc/moe_w4a16_ext.cu (CPU only):
    {name: (KS, RB, NT8, DSS, GATED, MINB, SFGEN, ADAPT, XR, PW, DFL)}."""
    text = open(os.path.join(PKG, "csrc", "moe_w4a16_ext.cu")).read()
    out = {}
    for m in _re.finditer(r'MOE_VARIANT\("(\w+)",\s*([^)]*)\)', text):
        vals = [v.strip() for v in m.group(2).split(",")]
        out[m.group(1)] = tuple(int(v) if v.lstrip("-").isdigit() else (v == "true") for v in vals)
    return out


def board_name(t, variants=None):
    """Our variant name of a board VARIANTS tuple (nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt): decodes the board's packed
    `dss` field (DSS = dss % 64 (< 16: register ring), XR = dss/1024 % 4, K2 PW = dss/16384 % 2, DFL = dss/2^25 % 4 == 2)."""
    variants = variants or ext_variants()
    nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt = t
    assert nw == 8 and dss % 64 < 16
    want = (ks, rb, nt8, dss % 64, bool(gated), minb, bool(sfgen), bool(adapt), (dss // 1024) % 4,
            bool(not gated and (dss // 16384) % 2), (dss // 33554432) % 4 == 2)
    hits = [n for n, v in variants.items() if v == want]
    assert len(hits) == 1, (t, want, hits)
    return hits[0]


def board_constants():
    """DEFAULTS / DEFAULTS_BOARD / BS_CHUNK of the board file, read with ast (the file is not executed)."""
    tree = _ast.parse(open(BOARD).read())
    got = {}
    for node in tree.body:
        if isinstance(node, _ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], _ast.Name) \
                and node.targets[0].id in ("DEFAULTS", "DEFAULTS_BOARD", "BS_CHUNK"):
            got[node.targets[0].id] = _ast.literal_eval(node.value)
    return got
