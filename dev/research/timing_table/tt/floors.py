"""Byte / FLOP floors per operation, computed from each problem's reference.py formula (never from ncu dram bytes).

Two versions of every floor (spec ADDENDUM 1):
  nominal     4.8 TB/s and 989 TFLOP/s: the reference SOL's basis (a hard limit nobody can beat)
  achievable  bytes / BW(size), BW(size) = the MEASURED single-kernel streaming curve of dev/kb/decode_layer.md
              D-RF-ROOF / job 0245 (problems/decode_layer/rebase/ROOFLINE_np2b.md line 25): 4 / 12.6 / 28.5 / 61 / 87 / 128 MB
              -> 2.45 / 3.37 / 3.79 / 4.10 / 4.18 / 4.27 TB/s, >= 520 MB 4.42-4.45 TB/s.  Log-linear in size, clamped at the ends.
              PLACEHOLDER until window B's SOL stream arm exists.  The FLOP side has no measured curve yet: = nominal.

Components are the pieces of the reference formula; a kernel's floor is the sum of its components' bytes and FLOPs
(then max(bytes/BW, flops/F)).  Per shape, sum_k bytes_k = the reference's byte total and sum_k flops_k = its FLOP total
exactly (unit test), so max(sum_k byte_floor_k, sum_k flop_floor_k) == the shape's speed_of_light_ns.
"""
import contextlib
import math
from dataclasses import dataclass, field

from .refmodel import NOMINAL_HW, RefModel

BW_NOM = NOMINAL_HW["hbm_bytes_per_s"]            # B/s
FL_NOM = NOMINAL_HW["bf16_dense_flops_per_s"]     # FLOP/s
# (MB, TB/s) MEASURED job 0245 (bw_probe, cold L2, one kernel)
BW_CURVE_MB_TBPS = [(4.0, 2.45), (12.6, 3.37), (28.5, 3.79), (61.0, 4.10), (87.0, 4.18), (128.0, 4.27), (520.0, 4.43)]
BW_CURVE_CITE = "dev/kb/decode_layer.md D-RF-ROOF / job 0245 (ROOFLINE_np2b.md:25): 2.45/3.37/3.79/4.10/4.18/4.27 TB/s at 4/12.6/28.5/61/87/128 MB; 4.42-4.45 at >=520 MB"


# the curve make_floor uses: the job-0245 PLACEHOLDER until a measured stream-arm file is given (use_curve)
_ACTIVE = dict(points=BW_CURVE_MB_TBPS, basis="PLACEHOLDER job 0245 curve", cite=BW_CURVE_CITE, measured=False)


@contextlib.contextmanager
def use_curve(points, basis, cite):
    """Temporarily replace the achievable-bandwidth curve (window B's measured stream arm).  points = [(MB, TB/s)] sorted by MB."""
    global _ACTIVE
    old = _ACTIVE
    _ACTIVE = dict(points=sorted((float(m), float(b)) for m, b in points), basis=basis, cite=cite, measured=True)
    try:
        yield
    finally:
        _ACTIVE = old


def active_curve():
    return dict(_ACTIVE)


def achievable_bw(nbytes, points=None):
    """B/s a single kernel can stream `nbytes` at (log-linear interpolation of the measured curve, clamped)."""
    mb = nbytes / 1e6
    pts = points if points is not None else _ACTIVE["points"]
    if mb <= pts[0][0]:
        return pts[0][1] * 1e12
    if mb >= pts[-1][0]:
        return pts[-1][1] * 1e12
    for (m0, b0), (m1, b1) in zip(pts, pts[1:]):
        if m0 <= mb <= m1:
            w = (math.log(mb) - math.log(m0)) / (math.log(m1) - math.log(m0))
            return (b0 + w * (b1 - b0)) * 1e12
    raise AssertionError


@dataclass
class Floor:
    nbytes: float
    flops: float
    byte_us_nom: float = 0.0
    flop_us_nom: float = 0.0
    floor_us_nom: float = 0.0
    bind_nom: str = "none"
    ach_bw_tbps: float = 0.0
    byte_us_ach: float = 0.0
    flop_us_ach: float = 0.0
    floor_us_ach: float = 0.0
    bind_ach: str = "none"


def make_floor(nbytes, flops):
    f = Floor(float(nbytes), float(flops))
    f.byte_us_nom = nbytes / BW_NOM * 1e6
    f.flop_us_nom = flops / FL_NOM * 1e6
    f.floor_us_nom = max(f.byte_us_nom, f.flop_us_nom)
    f.bind_nom = "none" if f.floor_us_nom == 0 else ("bytes" if f.byte_us_nom >= f.flop_us_nom else "flops")
    if nbytes > 0:
        bw = achievable_bw(nbytes)
        f.ach_bw_tbps = bw / 1e12
        f.byte_us_ach = nbytes / bw * 1e6
    f.flop_us_ach = f.flop_us_nom                       # PLACEHOLDER: no measured tensor-rate curve
    f.floor_us_ach = max(f.byte_us_ach, f.flop_us_ach)
    f.bind_ach = "none" if f.floor_us_ach == 0 else ("bytes" if f.byte_us_ach >= f.flop_us_ach else "flops")
    return f


@dataclass
class Component:
    name: str
    nbytes: float
    flops: float
    note: str = ""


@dataclass
class ShapeFloors:
    problem: str
    case: dict
    components: dict                       # name -> Component
    sol_ns: float                          # the reference's own bound for this shape (with the judge's router terms)
    sol_bytes_ns: float
    sol_flops_ns: float
    assumptions: list = field(default_factory=list)
    router_distinct: float = 0.0           # passed to the reference (judge task.yml value, or implied from its SOL)
    router_load: float = 0.0
    # MoE touched-expert bookkeeping (zz change 3): the floor components use the ACTUAL routing when a routing file gives it,
    # else the IMPLIED (SOL-inverted) count; moe_implied keeps the implied-count component for the second column
    moe_basis: str = ""
    touched_used: float = None
    touched_implied: float = None
    touched_actual: float = None
    routes_used: float = None
    routes_implied: float = None
    routes_actual: float = None
    moe_implied: "Component" = None

    def total(self, names=None):
        names = names if names is not None else list(self.components)
        return (sum(self.components[n].nbytes for n in names), sum(self.components[n].flops for n in names))

    def floor_of(self, names):
        b, f = self.total([n for n in names if n in self.components])
        return make_floor(b, f)


_REFS = {}


def ref(problem):
    if problem not in _REFS:
        _REFS[problem] = RefModel(problem)
    return _REFS[problem]


# ------------------------------------------------------------------------------------------------ layer problems
LAYER_PROBLEMS = ("decode_layer", "prefill_layer")


def _layer_terms(r, case, touched, routes):
    """Components of decode_layer / prefill_layer speed_of_light_ns (same formula; copied term by term)."""
    C = r.const
    tokens = case["batch"] * case.get("q_len", 1)
    unpooled = C("UNPOOL_SLICE") if tokens <= C("SLICED_MAX_TOKENS") else C("HIDDEN")
    H, DE = C("HIDDEN"), C("D_EXPERT")
    qkv_w, o_w, pr_w, un_w = C("QKV_SIZE") * H, H * C("Q_SIZE"), DE * H, unpooled * DE
    per_expert = 3 * DE * DE
    attended = min(case["ctx"], C("SLIDING_WINDOW")) if case["layer"] == "sliding" else case["ctx"]
    kv_tokens = case["batch"] * attended * r.ns["_shortest_share"](case.get("spread", "fixed"))
    comps = {
        "qkv": Component("qkv", 2 * qkv_w, 2.0 * tokens * qkv_w, "bf16 weights W[2304,8192]"),
        "o": Component("o", 2 * o_w, 2.0 * tokens * o_w, "bf16 weights W[8192,1024]"),
        "pooler": Component("pooler", 2 * pr_w, 2.0 * tokens * pr_w, "bf16 weights W[4096,8192]"),
        "unpooler": Component("unpooler", 2 * un_w, 2.0 * tokens * un_w,
                              f"bf16 weights, {'1/8 slice (<=8 tokens)' if unpooled != H else 'full'}"),
        "router": Component("router", 4 * C("N_EXPERTS") * H, 2.0 * tokens * C("N_EXPERTS") * H, "fp32 (hi+lo) router weights"),
        "moe": Component("moe", touched * per_expert * (0.5 + 1 / C("BLOCK")), 2.0 * routes * per_expert,
                         f"touched experts {touched:.3f}, routes {routes:.1f}, NVFP4 weights + block scales"),
        "attn": Component("attn", kv_tokens * C("KV_SIZE") * 2, 4.0 * kv_tokens * case.get("q_len", 1) * C("Q_SIZE"),
                          f"FP8 KV of {kv_tokens:.0f} tokens"),
        "acts": Component("acts", tokens * H * (4 + 2) * 2, 0.0, "residual stream fp32 + hidden bf16, read + write"),
    }
    return comps, tokens, per_expert


def _router_floor_terms(r, case, tokens, per_expert):
    C = r.const
    touched0 = 1 if tokens < 16 else 2 if tokens < 128 else 6
    return float(touched0), float(tokens)


def _moe_choice(moe_implied, touched, routes, implied, routing, notes, make_moe):
    """-> dict of the ShapeFloors MoE fields: ACTUAL routing (a routing file) wins, the IMPLIED (SOL-inverted) one is kept as a
    second column.  `routing` = dict(touched, routes, source) or None."""
    out = dict(moe_implied=moe_implied, touched_implied=touched, routes_implied=routes)
    if routing is not None:
        out.update(moe_used=make_moe(routing["touched"], routing["routes"]), touched_actual=float(routing["touched"]),
                   routes_actual=float(routing["routes"]), touched_used=float(routing["touched"]), routes_used=float(routing["routes"]),
                   moe_basis=f"ACTUAL routing ({routing['source']})")
        notes.append(f"MoE byte floor from the ACTUAL touched experts {routing['touched']} / routes {routing['routes']} "
                     f"({routing['source']}); the IMPLIED (SOL-inverted) count {touched:.3f} is kept in the implied columns")
    else:
        out.update(moe_used=moe_implied, touched_used=touched, routes_used=routes,
                   moe_basis="IMPLIED (SOL-inverted)" if implied else "lower bound (no judge SOL, no routing file)")
    return out


def layer_floors(problem, case, judge_sol_ns=None, routing=None):
    """case keys: batch, ctx, layer, q_len, spread.  judge_sol_ns (profile JSON 'speed_of_light_ns') pins the router terms
    (task.yml router_load / router_distinct are hidden): the term that makes the reference formula reproduce the judge's
    bound is solved for and passed back into the reference function.  Without it the lower-bound values are used."""
    r = ref(problem)
    C = r.const
    kw = {k: case[k] for k in ("batch", "ctx", "layer") if k in case}
    kw["q_len"] = case.get("q_len", 1)
    kw["spread"] = case.get("spread", "fixed")
    _, tokens, per_expert = _layer_terms(r, case, 1.0, 1.0)
    touched, routes = _router_floor_terms(r, case, tokens, per_expert)
    share = C("ROUTING_SHARE")
    notes = []
    base = r.sol_ns(router_distinct=0.0, router_load=0.0, **kw)
    distinct = load = 0.0
    if judge_sol_ns is not None and judge_sol_ns > base * (1 + 1e-6):
        # memory branch first: bytes(touched) = judge_sol * BW
        bytes_floor = r.sol_bytes_ns(router_distinct=0.0, router_load=0.0, **kw)
        flops_floor = r.sol_flops_ns(router_distinct=0.0, router_load=0.0, **kw)
        per_touched = per_expert * (0.5 + 1 / C("BLOCK"))
        if bytes_floor >= flops_floor:
            need = judge_sol_ns * 1e-9 * BW_NOM
            have = bytes_floor * 1e-9 * BW_NOM
            touched = touched + (need - have) / per_touched
            distinct = touched / share
            notes.append(f"touched experts {touched:.3f} IMPLIED by inverting the judge speed_of_light_ns {judge_sol_ns/1e3:.2f} us "
                         f"(router_distinct {distinct:.3f}); the judge's task.yml values are hidden")
        else:
            need = judge_sol_ns * 1e-9 * FL_NOM
            have = flops_floor * 1e-9 * FL_NOM
            routes = routes + (need - have) / (2.0 * per_expert)
            load = routes / share
            notes.append(f"routes {routes:.1f} IMPLIED by inverting the judge speed_of_light_ns {judge_sol_ns/1e3:.2f} us (FLOP branch)")
    else:
        notes.append("router terms at the reference's lower-bound values (no judge speed_of_light_ns given or equal to it)")
    implied = judge_sol_ns is not None and judge_sol_ns > base * (1 + 1e-6)
    comps_imp, _, _ = _layer_terms(r, case, touched, routes)
    sf_extra = _moe_choice(comps_imp["moe"], touched, routes, implied, routing, notes,
                           lambda t, rr: _layer_terms(r, case, t, rr)[0]["moe"])
    comps = dict(comps_imp)
    comps["moe"] = sf_extra.pop("moe_used")
    # the reference function is the oracle for the totals (the unit test compares the components against it)
    rk = dict(kw, router_distinct=distinct, router_load=load)
    return ShapeFloors(problem, dict(case), comps, r.sol_ns(**rk), r.sol_bytes_ns(**rk), r.sol_flops_ns(**rk), notes, distinct, load,
                       **sf_extra)


# ---------------------------------------------------------------------------------------------- single-kernel problems
def moe_floors(case, judge_sol_ns=None, routing=None):
    """case: bs, sharding ('ep8')."""
    r = ref("moe_w4a16")
    C = r.const
    _, count = C("LOCAL")[case["sharding"]]
    share = C("ROUTING_SHARE")
    routes = max(case["bs"] * C("ROUTED_PER_TOKEN") * count / C("N_EXPERTS"), 0.0)
    per_expert = 3 * C("D_EXPERT") * C("D_HIDDEN")
    touched, notes, distinct, load = 1.0, [], 0.0, 0.0
    base = r.sol_ns(router_distinct=0.0, router_load=0.0, **case)
    if judge_sol_ns is not None and judge_sol_ns > base * (1 + 1e-6):
        fb = r.sol_flops_ns(router_distinct=0.0, router_load=0.0, **case)
        bb = r.sol_bytes_ns(router_distinct=0.0, router_load=0.0, **case)
        if bb >= fb:
            touched += (judge_sol_ns - bb) * 1e-9 * BW_NOM / (per_expert * (0.5 + 1 / C("BLOCK")))
            distinct = touched / share
            notes.append(f"touched experts {touched:.3f} IMPLIED from the judge speed_of_light_ns {judge_sol_ns/1e3:.2f} us")
        else:
            routes += (judge_sol_ns - fb) * 1e-9 * FL_NOM / (2.0 * per_expert)
            load = routes / share
            notes.append(f"routes {routes:.1f} IMPLIED from the judge speed_of_light_ns (FLOP branch)")
    else:
        notes.append("touched experts at the lower bound 1 (no judge speed_of_light_ns for this shape or equal to it)")
    def make_moe(t, rr):
        wb = t * per_expert * (0.5 + 1 / C("BLOCK"))
        return Component("moe", wb + case["bs"] * C("D_HIDDEN") * 2 * 2, 2.0 * rr * per_expert,
                         f"touched {t:.3f}, routes {rr:.1f}; weights {wb/1e6:.2f} MB + activations")
    implied = judge_sol_ns is not None and judge_sol_ns > base * (1 + 1e-6)
    extra = _moe_choice(make_moe(touched, routes), touched, routes, implied, routing, notes, make_moe)
    comps = {"moe": extra.pop("moe_used")}
    rk = dict(case, router_distinct=distinct, router_load=load)
    return ShapeFloors("moe_w4a16", dict(case), comps, r.sol_ns(**rk), r.sol_bytes_ns(**rk), r.sol_flops_ns(**rk), notes, distinct, load,
                       **extra)


def attention_floors(case):
    """case: batch, ctx, heads, layer, q_len, spread."""
    r = ref("attention_decode")
    kw = {k: case[k] for k in ("batch", "ctx", "heads", "layer") if k in case}
    kw["q_len"] = case.get("q_len", 1)
    kw["spread"] = case.get("spread", "fixed")
    C = r.const
    hq, hkv = C("HEADS")[kw["heads"]]
    attended = min(kw["ctx"], C("SLIDING_WINDOW")) if kw["layer"] == "sliding" else kw["ctx"]
    tokens = kw["batch"] * attended * r.ns["_shortest_share"](kw["spread"])
    nb = tokens * hkv * C("HEAD_DIM") * 2 + kw["batch"] * kw["q_len"] * (2 * hq + 2 * hkv) * C("HEAD_DIM") * 2 * 2
    fl = 4.0 * tokens * kw["q_len"] * hq * C("HEAD_DIM")
    comps = {"attn": Component("attn", nb, fl, f"FP8 KV of {tokens:.0f} tokens + q/out activations")}
    return ShapeFloors("attention_decode", dict(case), comps, r.sol_ns(**kw), r.sol_bytes_ns(**kw), r.sol_flops_ns(**kw), [])


def bf16_floors(case):
    """case: m, layer (qkv_gate / o / pooler / unpooler / router)."""
    r = ref("bf16_proj")
    C = r.const
    m, layer = case["m"], case["layer"]
    n, k = r.ns["out_features"](layer, m), C("LAYERS")[layer][1]
    wb = 4 if layer in C("FP32_LAYERS") else 2
    comps = {"proj": Component("proj", n * k * wb + m * k * 2 + m * n * wb, 2.0 * m * n * k, f"{layer} m={m}, N={n}, K={k}")}
    return ShapeFloors("bf16_proj", dict(case), comps, r.sol_ns(m=m, layer=layer), r.sol_bytes_ns(m=m, layer=layer),
                       r.sol_flops_ns(m=m, layer=layer), [])


def shape_floors(problem, case, judge_sol_ns=None, routing=None):
    if problem in LAYER_PROBLEMS:
        return layer_floors(problem, case, judge_sol_ns, routing)
    if problem == "moe_w4a16":
        return moe_floors(case, judge_sol_ns, routing)
    if problem == "attention_decode":
        return attention_floors(case)
    if problem == "bf16_proj":
        return bf16_floors(case)
    raise KeyError(problem)
