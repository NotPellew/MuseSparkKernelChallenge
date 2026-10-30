"""FT-1 floors: each problem's reference.py speed_of_light_ns split into per-component floors, then per role.

The components are the terms of the reference formula itself (byte terms and FLOP terms, same constants, read from
the problem's reference.py module), so for any (router_load, router_distinct):
    max(sum(bytes) / BW, sum(flops) / F) == reference.speed_of_light_ns(...)      (test_ft1.py, exact to 1e-9)
A component's floor (floor_sol) is its byte term / BW when the shape is byte-bound overall, its FLOP term / F when it
is FLOP-bound: the floors then sum to the SOL exactly. The judge's hidden router_load / router_distinct (task.yml) are
back-solved from the judge's own speed_of_light_ns of the shape (the board run's okc profile JSON). This is NOT ncu
DRAM bytes (those undercount weights left in L2 under --cache-control none: D0 correction, 2026-10-30).

floor_actual: the same split with THIS input's routing (local routes / distinct local experts actually hit, share 1.0
instead of the reference's ROUTING_SHARE 0.75 lower bound). Separate column; it does not have to sum to the judge SOL.

Roles: decode qkv / o / pooler / router / unpooler / experts / attention / glue (layer activation I/O is assigned to
the glue role: the residual / norm kernels read and write it; documented, not measured). Groups used when the kernel
split does not separate roles: pooler+router, dense_group (T > 32: cuBLAS / custom projections).
CPU only; needs torch importable (the reference modules import it), e.g. .venv-judge/bin/python.
"""
from __future__ import annotations

import contextlib
import importlib
import sys

from ft1_common import JUDGE_HW, PROBLEMS, REPO

_REFS: dict[str, object] = {}

DECODE_GROUPS = {"pooler+router": ("pooler", "router"),
                 "dense_group": ("qkv", "o", "pooler", "router", "unpooler")}


def ref(pkey: str):
    """import problems/<p>/reference.py under its own name (as replica_core.load_reference)"""
    if pkey not in _REFS:
        pdir = str(REPO / PROBLEMS[pkey][1])
        for m in ("reference", "checks", "nvfp4"):
            sys.modules.pop(m, None)
        sys.path.insert(0, pdir)
        try:
            _REFS[pkey] = importlib.import_module("reference")
        finally:
            with contextlib.suppress(ValueError):
                sys.path.remove(pdir)
            for m in ("reference", "checks", "nvfp4"):
                sys.modules.pop(m, None)
    return _REFS[pkey]


def kw(case: dict) -> dict:
    return {k: v for k, v in case.items() if k not in ("load", "weight", "repeats", "seed", "idx") and not k.startswith("_")}


# ------------------------------------------------------------------------------------------------ components
def components(pkey: str, case: dict, router_load: float = 0.0, router_distinct: float = 0.0,
               share: float | None = None) -> dict[str, tuple[float, float]]:
    """{component: (bytes, flops)} = the terms of reference.speed_of_light_ns. share: None = the reference's
    ROUTING_SHARE (the SOL); 1.0 = actual routing (router_load / router_distinct = this input's local routes / distinct)."""
    R = ref(pkey)
    c = kw(case)
    if pkey == "decode":
        sh = R.ROUTING_SHARE if share is None else share
        tokens = c["batch"] * c.get("q_len", 1)
        unpooled = R.UNPOOL_SLICE if tokens <= R.SLICED_MAX_TOKENS else R.HIDDEN
        touched = max(1 if tokens < 16 else 2 if tokens < 128 else 6, sh * router_distinct)
        local_routes = max(tokens, sh * router_load)
        if share == 1.0:   # actual routing: the counted values, not the lower bounds
            touched, local_routes = router_distinct, router_load
        per_expert = 3 * R.D_EXPERT * R.D_EXPERT
        attended = min(c["ctx"], R.SLIDING_WINDOW) if c["layer"] == "sliding" else c["ctx"]
        kv_tokens = c["batch"] * attended * R._shortest_share(c.get("spread", "fixed"))
        H, q = R.HIDDEN, c.get("q_len", 1)
        mats = {"qkv": R.QKV_SIZE * H, "o": H * R.Q_SIZE, "pooler": R.D_EXPERT * H, "unpooler": unpooled * R.D_EXPERT}
        out = {k: (2.0 * n, 2.0 * tokens * n) for k, n in mats.items()}
        out["router"] = (4.0 * R.N_EXPERTS * H, 2.0 * tokens * R.N_EXPERTS * H)
        out["experts"] = (touched * per_expert * (0.5 + 1 / R.BLOCK), 2.0 * local_routes * per_expert)
        out["attention"] = (kv_tokens * R.KV_SIZE * 2.0, 4.0 * kv_tokens * q * R.Q_SIZE)
        out["activations"] = (tokens * H * (4 + 2) * 2.0, 0.0)
        return out
    if pkey == "moe":
        sh = R.ROUTING_SHARE if share is None else share
        _, count = R.LOCAL[c["sharding"]]
        touched = max(1.0, sh * router_distinct)
        routes = max(c["bs"] * R.ROUTED_PER_TOKEN * count / R.N_EXPERTS, sh * router_load)
        if share == 1.0:
            touched, routes = router_distinct, router_load
        per_expert = 3 * R.D_EXPERT * R.D_HIDDEN
        return {"expert_weights": (touched * per_expert * (0.5 + 1 / R.BLOCK), 2.0 * routes * per_expert),
                "activations": (c["bs"] * R.D_HIDDEN * 2 * 2.0, 0.0)}
    if pkey == "attn":
        hq, hkv = R.HEADS[c["heads"]]
        attended = min(c["ctx"], R.SLIDING_WINDOW) if c["layer"] == "sliding" else c["ctx"]
        tokens = c["batch"] * attended * R._shortest_share(c.get("spread", "fixed"))
        q = c.get("q_len", 1)
        return {"kv": (tokens * hkv * R.HEAD_DIM * 2.0, 4.0 * tokens * q * hq * R.HEAD_DIM),
                "q_o": (c["batch"] * q * (2 * hq + 2 * hkv) * R.HEAD_DIM * 2 * 2.0, 0.0)}
    raise KeyError(pkey)


def sol_ns(comps: dict, hw: dict = JUDGE_HW) -> float:
    b = sum(x[0] for x in comps.values())
    f = sum(x[1] for x in comps.values())
    return 1e9 * max(b / hw["hbm_bytes_per_s"], f / hw["bf16_dense_flops_per_s"])


def regime(comps: dict, hw: dict = JUDGE_HW) -> str:
    b = sum(x[0] for x in comps.values()) / hw["hbm_bytes_per_s"]
    f = sum(x[1] for x in comps.values()) / hw["bf16_dense_flops_per_s"]
    return "bytes" if b >= f else "flops"


def comp_floors_us(comps: dict, hw: dict = JUDGE_HW) -> dict[str, float]:
    """per component, us, in the shape's binding regime: sums to sol_ns / 1e3 exactly"""
    i = 0 if regime(comps, hw) == "bytes" else 1
    d = hw["hbm_bytes_per_s"] if i == 0 else hw["bf16_dense_flops_per_s"]
    return {k: 1e6 * v[i] / d for k, v in comps.items()}


def ref_sol_ns(pkey: str, case: dict, router_load=0.0, router_distinct=0.0) -> float:
    """the reference's own function (the unit test's ground truth)"""
    R = ref(pkey)
    extra = {} if pkey == "attn" else {"router_load": router_load, "router_distinct": router_distinct}
    return float(R.speed_of_light_ns(**kw(case), hw=JUDGE_HW, **extra))


# ------------------------------------------------------------------------------------------------ back-solve
def backsolve(pkey: str, case: dict, judge_ns: float, tol: float = 1e-4) -> dict:
    """router_load / router_distinct that reproduce the judge's speed_of_light_ns for this shape.
    -> {router_load, router_distinct, regime, sol_ns (ours with them), rel_err, note}"""
    if pkey == "attn":
        s = sol_ns(components(pkey, case))
        return {"router_load": 0.0, "router_distinct": 0.0, "regime": regime(components(pkey, case)), "sol_ns": s,
                "rel_err": abs(s - judge_ns) / judge_ns, "note": "no routing term"}

    def f(rl, rd):
        return sol_ns(components(pkey, case, rl, rd))
    s0 = f(0.0, 0.0)
    note = ""
    rl, rd = 0.0, 0.0
    if judge_ns > s0 * (1 + tol):
        hi = 32 / ref(pkey).ROUTING_SHARE    # ep8 / decode: 32 local experts
        if f(0.0, hi) >= judge_ns:   # byte branch: bisection on router_distinct
            lo_, hi_ = 0.0, hi
            for _ in range(200):
                mid = 0.5 * (lo_ + hi_)
                lo_, hi_ = (mid, hi_) if f(0.0, mid) < judge_ns else (lo_, mid)
            rd = 0.5 * (lo_ + hi_)
        else:                        # FLOP branch: bisection on router_load (rd at its max)
            rd = hi
            lo_, hi_ = 0.0, 1e7
            for _ in range(300):
                mid = 0.5 * (lo_ + hi_)
                lo_, hi_ = (mid, hi_) if f(mid, rd) < judge_ns else (lo_, mid)
            rl = 0.5 * (lo_ + hi_)
            note = "FLOP branch: router_distinct set to its max (byte term below the FLOP term)"
    elif judge_ns < s0 * (1 - tol):
        note = f"judge SOL {judge_ns:.0f} ns below our minimum {s0:.0f} ns (lower-bound terms disagree)"
    s = f(rl, rd)
    c = components(pkey, case, rl, rd)
    return {"router_load": rl, "router_distinct": rd, "regime": regime(c), "sol_ns": s,
            "rel_err": abs(s - judge_ns) / judge_ns, "note": note}


# ------------------------------------------------------------------------------------------------ roles
def role_of_component(pkey: str, comp: str) -> str:
    if pkey == "decode":
        return "glue" if comp == "activations" else comp
    return {"moe": "moe", "attn": "attention"}[pkey]


def role_floors_us(pkey: str, comps: dict, roles_present: list[str] | None = None) -> dict[str, float]:
    """floor per role (us, binding regime). roles_present: the roles the kernel split produced (decode groups:
    'pooler+router', 'dense_group'); a component whose role has no kernel goes to 'unassigned:<comp>' so the sum
    still equals the SOL (the gate)."""
    cf = comp_floors_us(comps)
    base: dict[str, float] = {}
    for k, v in cf.items():
        r = role_of_component(pkey, k)
        base[r] = base.get(r, 0.0) + v
    if roles_present is None:
        return base
    out: dict[str, float] = {}
    used = set()
    for r in roles_present:
        if r in out:
            continue
        members = DECODE_GROUPS.get(r, (r,)) if pkey == "decode" else (r,)
        out[r] = sum(base.get(m, 0.0) for m in members if m not in used)
        used.update(members)
    for r, v in base.items():
        if r not in used:
            out[f"unassigned:{r}"] = v
    return out
