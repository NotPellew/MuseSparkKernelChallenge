"""Config-driven input assembly.  A config (JSON) lists inputs by `kind`; each kind is a function registered below, so a new
window-B file format = one new function + one `register` line.  Kinds:

  nsys_trace    {"path", "shape": case, "flush_pattern": regex}                    -> kernels of that shape (clean node trace, rules A/B)
  c7_event      {"path", "shape": case}                      -> clean event median of that shape (c7 summary.txt)
  clean_json    {"path"}                                     -> tt-clean-v1 file (FT-1/FT-2 P1): event medians (+ per-kernel split)
  smi           {"path", "shape": case}                      -> nvidia-smi clock context (P4)
  judge_profile {"path"}                                     -> all scored shapes from an okc profile JSON (profiler GPU time)
  ncu_sass      {"path", "tags": {tag: case}}                -> PC-sampling stall shares by SASS class, kernels in tag order
  stamps_r3z    {"paths": [...], "arm", "clean_arm", "phases_only"}  -> MoE c1b stamp phases (+ clean event kernel row; with "phases_only": true the
                                                              kernels / clean time of ft_nsys / ft_clean stay and only the phases are added).
                                                              The ft_phase `stamp` pass of the MoE writes `stp_h200_pft.json` from round2/stp_run.py (same
                                                              `cases.bsN.<arm>` stamp medians as the round3z files: CLAIMED compatible, check on the first file)
  stamps_v3p    {"paths": [...], "arm", "clean_arm"}
  phases_json   {"path"}                                     -> tt-phases-v1 file (any problem)
  routing_json  {"path"}                                     -> tt-routing-v1 file: ACTUAL touched experts per shape (zz change 3)
  ft_clean      {"dir", "process": "A", "pair": "B", "smi": "smi_p1A.csv", "routing": false}  -> FT-2 / ft_phase P1: time_<A|B>.jsonl (clean = p50 - replay overhead, A/A noted)
  ft_nsys       {"dir", "tag": "n"}                          -> FT-2 / ft_phase P2: kernels_n / gaps_n / shapes_n (node trace already cut per shape, rules A + B)
  ft_phase      {"files": [phase_<key>_c<N>.csv], "kernels": kernels_n.csv, "include_stall_reasons": false}
                                                              -> ncu-proportion phases (share only), attached to the nsys kernel they were measured in
  ft1_clean     {"path": p1/time_main.json, "side": "board", "aa_path", "routing": true, "smi"}  -> FT-1 P1 clean time (+ routing of moe / decode, + P4 clocks)

Top-level config keys of the zz changes (all optional except the router flag of the layer problems):
  router_folded_into_pooler  bool (REQUIRED for decode_layer / prefill_layer; explicit, never inferred) + optional
                             router_folded_overrides [{"match": {case fields}, "value": bool}] for shapes that differ
  achievable_source          "placeholder" (default, job-0245 curve) | {"kind":"stream_arm","path"} (tt-stream-v1: sort by achievable)
  latency_floor              null | {"kind":"noop_launch","path"} (tt-noop-v1: the only source of a latency floor)
  score_weights              null | {"path": okc profile JSON} (weights + times of the score-weighted columns)
"""
import glob
import json
import os

from .model import KernelObs, PhaseObs, ShapeObs
from . import score as score_mod
from .readers import event_timing, ft, judge_profile, measured, ncu_sass, nsys_trace, smi, stamps
from .roles import case_from_judge, role_of, shape_id

REGISTRY = {}


def register(kind):
    def deco(fn):
        REGISTRY[kind] = fn
        return fn
    return deco


class Ctx:
    def __init__(self, root, problem, candidate):
        self.root, self.problem, self.candidate = root, problem, candidate
        self.shapes = {}          # shape_id -> ShapeObs
        self.phases = {}          # shape_id -> [PhaseObs]
        self.judge_sol_ns = {}    # (batch, ctx, layer, q_len) or (bs,) or (m, layer) -> ns
        self.routing = {}         # sol_key -> dict(touched, routes, source): ACTUAL routing of the traced run
        self.curve = None         # measured stream arm (dict) or None = placeholder curve
        self.latency = None       # measured no-op launch floor (LatencyFloor) or None
        self.score = None         # ScoreModel or None
        self.router_folded = None            # bool or None (not configured)
        self.router_overrides = []
        self.log = []

    def router_folded_for(self, case):
        for o in self.router_overrides:
            if all(case.get(k) == v for k, v in o["match"].items()):
                return bool(o["value"])
        return self.router_folded

    def p(self, path):
        return path if os.path.isabs(path) else os.path.join(self.root, path)

    def shape(self, case):
        sid = shape_id(case)
        if sid not in self.shapes:
            self.shapes[sid] = ShapeObs(self.candidate, self.problem, dict(case), [])
        return self.shapes[sid]


def sol_key(case):
    if "bs" in case:
        return ("bs", case["bs"], case.get("sharding", "ep8"))
    if "m" in case:
        return ("m", case["m"], case["layer"])
    return ("layer", case["batch"], case["ctx"], case["layer"], case.get("q_len", 1))


def rel(ctx, path):
    ap = os.path.abspath(path)
    return os.path.relpath(ap, ctx.root) if ap.startswith(os.path.abspath(ctx.root)) else path


@register("nsys_trace")
def _nsys(ctx, spec):
    path = ctx.p(spec["path"])
    ks, span, n = nsys_trace.read_kernels(path, spec.get("flush_pattern", "replica_flush"))
    so = ctx.shape(spec["shape"])
    for k in ks:
        k.source = rel(ctx, path)
    so.kernels, so.span_us, so.n_replays, so.source, so.pass_name = ks, span, n, rel(ctx, path), "nsys"


@register("c7_event")
def _c7(ctx, spec):
    path = ctx.p(spec["path"])
    d = event_timing.read_c7_summary(path)
    so = ctx.shape(spec["shape"])
    so.clean_event_us = d["median_us"]
    so.clean_event_src = f"{rel(ctx, path)} C7_TIME n={d['n']} (CUDA events, graph replay, no profiler)"


@register("clean_json")
def _clean(ctx, spec):
    d = event_timing.read_clean_json(ctx.p(spec["path"]))
    for s in d["shapes"]:
        so = ctx.shape(s["case"])
        so.clean_event_us = s["median_us"]
        so.clean_event_src = f"{rel(ctx, ctx.p(spec['path']))} {d.get('pass', 'P1')} n={s.get('n')}"
        if s.get("smi"):
            so.smi = s["smi"]


@register("smi")
def _smi(ctx, spec):
    path = ctx.p(spec["path"])
    d = smi.read(path)
    d["file"] = rel(ctx, path)
    ctx.shape(spec["shape"]).smi = d


@register("judge_profile")
def _judge(ctx, spec):
    path = ctx.p(spec["path"])
    summ, shapes = judge_profile.read(path)
    for s in shapes:
        case = case_from_judge(ctx.problem, s["case"])
        ctx.judge_sol_ns[sol_key(case)] = s["sol_ns"]
        if spec.get("sol_only"):
            continue
        so = ctx.shape(case)
        so.kernels = judge_profile.to_kernel_obs(s["kernels"], rel(ctx, path))
        so.judge_median_us, so.judge_sol_us, so.source, so.pass_name = s["median_us"], s["sol_us"], rel(ctx, path), "profile"
        so.clean_event_us = None
        if s.get("hidden"):
            so.notes.append(f"the profile lists only the top kernels: {s['hidden']} smaller kernels are hidden (their time and floors are not in this table)")
        so.notes.append(f"judge event median {s['event_median_us']:.2f} us; profiler busy {s['busy_us']} us" if s["busy_us"] else
                        f"judge event median {s['event_median_us']:.2f} us")


@register("ncu_sass")
def _sass(ctx, spec):
    path = ctx.p(spec["path"])
    blocks = ncu_sass.dedupe_consecutive(ncu_sass.read(path))
    tags = list(spec["tags"].items())
    per = len(blocks) // len(tags)
    for ti, (tag, case) in enumerate(tags):
        for name, classes in blocks[ti * per:(ti + 1) * per]:
            role, _ = role_of(name, ctx.problem)
            ctx.phases.setdefault(shape_id(case), []).extend(
                ncu_sass.phase_obs(ctx.candidate, ctx.problem, case, role, classes, rel(ctx, path),
                                   pass_name=f"ncu SourceCounters PC sampling (all warp-stall samples), tag {tag}"))


def _stamp_cases(ctx, results, cand_label, source_pass, phases_only=False):
    for bs, phases, clean, info in results:
        case = {"bs": bs, "sharding": "ep8"}
        if phases_only:         # the FT / judge shapes carry `load`: attach to the shape of the same bs / sharding that ft_nsys made
            hit = [so.case for so in ctx.shapes.values() if so.case.get("bs") == bs and so.case.get("sharding") == "ep8"]
            if len(hit) != 1:
                raise ValueError(f"stamps phases_only: {len(hit)} shapes with bs={bs} ep8 (list ft_nsys / ft_clean before the stamps input)")
            case = hit[0]
        so = ctx.shape(case)
        so.candidate = cand_label
        for p in phases:
            p.candidate = cand_label
        src = ";".join(rel(ctx, x) for x in info["source"].split(";"))
        if not phases_only:
            ko = KernelObs(name=f"okc::moe_fused [{info['clean_arm']} clean arm]", pos=0, dur_us=clean, excl_a_us=clean, excl_b_us=clean,
                           overlap_us=0.0, gap_before_us=0.0, source=src, pass_name="clean event")
            so.kernels, so.span_us, so.n_replays, so.source, so.pass_name = [ko], clean, 1, src, "clean-event"
            so.clean_event_us, so.clean_event_src = clean, f"{src} arm {info['clean_arm']} (graph-replay CUDA events, includes launch ramp)"
        so.notes.append(f"stamped arm is {info.get('stamp_overhead_us', float('nan')):+.2f} us slower than the clean arm (phase us carry that)"
                        if "stamp_overhead_us" in info else "")
        for p in phases:
            p.source = src
        ctx.phases.setdefault(shape_id(case), []).extend(phases)


@register("stamps_r3z")
def _r3z(ctx, spec):
    res = stamps.read_r3z([ctx.p(x) for x in spec["paths"]], spec.get("arm", "V1s"), spec.get("clean_arm", "V1n"), ctx.candidate)
    _stamp_cases(ctx, res, ctx.candidate, "r3z", spec.get("phases_only", False))


@register("stamps_v3p")
def _v3p(ctx, spec):
    res = stamps.read_v3p([ctx.p(x) for x in spec["paths"]], spec.get("arm", "V3s"), spec.get("clean_arm", "V3"))
    _stamp_cases(ctx, res, ctx.candidate, "v3p", spec.get("phases_only", False))


@register("phases_json")
def _phases(ctx, spec):
    for p in stamps.read_generic(ctx.p(spec["path"])):
        ctx.phases.setdefault(shape_id(p.case), []).append(p)


@register("routing_json")
def _routing(ctx, spec):
    for r in measured.read_routing(ctx.p(spec["path"])):
        ctx.routing[sol_key(r["case"])] = r


def load_config(cfg, root):
    ctx = Ctx(root, cfg["problem"], cfg["candidate"])
    if "router_folded_into_pooler" in cfg:
        v = cfg["router_folded_into_pooler"]
        if not isinstance(v, bool):
            raise ValueError("router_folded_into_pooler must be true or false (an explicit per-candidate setting)")
        ctx.router_folded = v
    ctx.router_overrides = cfg.get("router_folded_overrides", [])
    a = cfg.get("achievable_source", "placeholder")
    if a != "placeholder":
        if not isinstance(a, dict) or a.get("kind") != "stream_arm":
            raise ValueError('achievable_source must be "placeholder" or {"kind": "stream_arm", "path": ...}')
        ctx.curve = measured.read_stream_arm(ctx.p(a["path"]))
        ctx.curve["path"] = rel(ctx, ctx.p(a["path"]))
    lf = cfg.get("latency_floor")
    if lf:
        if lf.get("kind") != "noop_launch":
            raise ValueError('latency_floor must be {"kind": "noop_launch", "path": ...} (a measured no-op launch file)')
        ctx.latency = measured.read_noop(ctx.p(lf["path"]))
        ctx.latency.source = rel(ctx, ctx.p(lf["path"])) + (f" ({ctx.latency.source})" if ctx.latency.source else "")
    sw = cfg.get("score_weights")
    if sw:
        ctx.score = score_mod.read(ctx.p(sw["path"]), cfg["problem"], rel(ctx, ctx.p(sw["path"])))
    # judge SOL first (floors need it), from a profile that may belong to another candidate (the SOL is a property of the shape)
    for spec in cfg.get("inputs", []):
        if spec["kind"] == "judge_profile" and spec.get("sol_only"):
            REGISTRY["judge_profile"](ctx, spec)
    for spec in cfg.get("inputs", []):
        if spec["kind"] == "judge_profile" and spec.get("sol_only"):
            continue
        REGISTRY[spec["kind"]](ctx, spec)
    return ctx


# ----------------------------------------------------------------------------------------------------- window B: FT-2 / ft_phase / FT-1
def _apply_ft_clean(ctx, rows, src_name, process, pair):
    for i, r in sorted(rows.items()):
        so = ctx.shape(r["case"])
        so.clean_event_us = r["clean_us"]
        so.clean_event_src = (f"{src_name} P1 process {process} p50 {r['p50_us']:.2f} us minus replay overhead {r['overhead_us']:.2f} us "
                              f"({r['overhead_note']}), n={r['n']} (CUDA events, graph replay, no profiler)")
        if r.get("aa_pct") is not None:
            so.notes.append(f"A/A: process {pair} p50 {r['pair_p50_us']:.2f} vs {process} {r['p50_us']:.2f} us (|diff| {r['aa_pct']:.2f} %)")
        if r.get("route"):
            so.notes.append(f"P1 route: {r['route']}")


@register("ft_clean")
def _ft_clean(ctx, spec):
    d = ctx.p(spec["dir"])
    proc, pair = spec.get("process", "A"), spec.get("pair", "B")
    rows = ft.read_p1(d, ctx.problem, proc, pair)
    _apply_ft_clean(ctx, rows, rel(ctx, d), proc, pair)
    if spec.get("routing"):     # needs the PROPOSED `routing` field of ftdrv.py's time records (WINDOWB_GAPS.md B1)
        got = ft.routing_dicts(rows, rel(ctx, d))
        if not got:
            raise ValueError(f"{d}: routing requested but no time record carries a `routing` field")
        for r in got:
            ctx.routing[sol_key(r["case"])] = r
    if spec.get("smi"):
        path = os.path.join(d, spec["smi"])
        info = smi.read(path, min_util=ft.SMI_BUSY_UTIL)
        info["file"] = rel(ctx, path)
        for r in rows.values():
            ctx.shape(r["case"]).smi = info


@register("ft_nsys")
def _ft_nsys(ctx, spec):
    d = ctx.p(spec["dir"])
    for i, r in ft.read_nsys(d, ctx.problem, spec.get("tag", "n")).items():
        if not r["kernels"]:
            ctx.log.append(f"ft_nsys: shape {i} {r['label']}: no kernels (failed in the driver); skipped")
            continue
        so = ctx.shape(r["case"])
        for k in r["kernels"]:
            k.source = rel(ctx, k.source)
        so.kernels, so.span_us, so.n_replays, so.source, so.pass_name = r["kernels"], r["span_us"], r["n"], rel(ctx, r["source"]), "nsys"
        if r["n_odd"]:
            so.notes.append(f"{r['n_odd']} of {r['n'] + r['n_odd']} replays had another kernel list and were left out of the medians")


@register("ft_phase")
def _ft_phase(ctx, spec):
    kern = ft.read_nsys(os.path.dirname(ctx.p(spec["kernels"])), ctx.problem, os.path.basename(spec["kernels"])[len("kernels_"):-len(".csv")])
    by_label = {r["label"]: r for r in kern.values()}
    files = sorted({g for f in spec["files"] for g in (glob.glob(ctx.p(f)) if any(c in f for c in "*?[") else [ctx.p(f)])})
    if not files:
        raise ValueError(f"ft_phase: no file matches {spec['files']}")
    blocks = ft.read_phase_csvs(files)
    for label, bl in blocks.items():
        nk = by_label.get(label, {}).get("kernels", [])
        for b, (ko, how) in zip(bl, ft.align_blocks(bl, nk)):
            obs = ft.phase_obs(ctx.candidate, ctx.problem, label, b, ko, how, spec.get("include_stall_reasons", False),
                               source=rel(ctx, b["file"]))
            ctx.phases.setdefault(shape_id(roles_case(ctx, label)), []).extend(obs)


def roles_case(ctx, label):
    from .roles import case_from_label
    return case_from_label(ctx.problem, label)


@register("ft1_clean")
def _ft1_clean(ctx, spec):
    path = ctx.p(spec["path"])
    side = spec.get("side", "board")
    rows = ft.read_ft1_p1(path, ctx.problem, ctx.root, side, ctx.p(spec["aa_path"]) if spec.get("aa_path") else None)
    for i, r in rows.items():
        so = ctx.shape(r["case"])
        so.clean_event_us = r["clean_us"]
        so.clean_event_src = (f"{rel(ctx, path)} FT-1 P1 side {side}: median {r['median_us']:.2f} us minus replay overhead "
                              f"{r['ov_us']:.2f} us, n={r['n']} (CUDA events, graph replay, no profiler)")
        if r["aa_pct"] is not None:
            so.notes.append(f"A/A (FT-1 aa process): |diff| {r['aa_pct']:.2f} %")
    if spec.get("routing"):
        for r in ft.routing_dicts(rows, rel(ctx, path), side):
            ctx.routing[sol_key(r["case"])] = r
    if spec.get("smi"):         # FT-1 P4 log of the P1 `main` process (ft1.sh: clk_<step>.csv; same first five columns as the c7 / FT-2 logs)
        sp = ctx.p(spec["smi"])
        info = smi.read(sp, min_util=ft.SMI_BUSY_UTIL)
        info["file"] = rel(ctx, sp)
        for r in rows.values():
            ctx.shape(r["case"]).smi = info
