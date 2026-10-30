"""Row assembly: observations + floors -> the numeric table rows (dicts), verdicts, time-moved flags, sorting.

Every number in a row is copied from a reader or computed here; the free-text columns (why_lost / needed / how_to_cut) are
always left empty for the agents.
"""
import dataclasses

from . import floors as F
from . import pdl
from .roles import ROLE_COMPONENTS, role_of, shape_id, short_name
from .score import SCORE_CITE

OPTIMAL_TOL = 0.05          # <= 5 % over the binding floor = optimal
MOVED_REL = 0.10            # attribution change between PDL credit rules that sets the time-moved flag
LATENCY_FRAC = 0.10         # binding floor < 10 % of the measured time = latency-bound (reviewer KernelLab, open point 2)
CEILING_NOTE = "ceiling, no latency floor"
MOVED_MIN_US = 0.005        # smallest neighbour transfer listed in moved_to_from
NA_SHARE = "n/a (share only); gain: kernel-level only"      # KernelLab must-fix 1: a share gives no per-phase time to gain
NA_NODATA = "n/a (no phase data); gain: kernel-level only"
NA_RULE8 = "n/a (stamp A/A above 1 % of the shape total, FT-1 rule 8: not counted)"
SHARE_LABEL = "ncu-proportion x clean time (overlap not resolved)"
FREE_TEXT = ["why_lost", "needed", "how_to_cut"]

COLUMNS = [
    "table", "problem", "candidate", "shape", "tokens", "op_type", "operation", "kernel", "role", "phase",
    "clean_us", "pct_of_shape_total", "clean_source", "clean_pass", "phase_split_source", "phase_split_pass",
    "phase_share_pct", "phase_us_share_x_clean",
    "dur_us", "excl_rule_a_us", "excl_rule_b_us", "overlap_us",
    "bytes_floor_mb", "flop_floor_gflop", "byte_floor_nominal_us", "flop_floor_nominal_us", "floor_nominal_us", "binding_nominal",
    "byte_floor_achievable_us", "flop_floor_achievable_us", "floor_achievable_us", "binding_achievable",
    "achievable_bw_tbps", "achievable_basis", "floor_kind", "floor_latency_us", "floor_note",
    "moe_floor_basis", "touched_experts_used", "touched_experts_implied", "touched_experts_actual", "bytes_floor_implied_mb",
    "excess_ratio_nominal", "excess_ratio_achievable",
    "verdict_nominal", "gain_nominal_us", "gain_nominal_pct_of_shape", "gain_rule_b_nominal_us",
    "verdict_achievable", "gain_achievable_us", "gain_achievable_pct_of_shape", "gain_note",
    "score_weight", "score_load", "score_pct_per_us", "score_load_pct_per_us", "gain_nominal_score_pct", "gain_achievable_score_pct",
    "score_note",
    "time_moved", "time_moved_detail", "moved_to_from", "role_source", "row_id",
] + FREE_TEXT


class ConfigError(ValueError):
    """The config contradicts the trace (router flag) or lacks a required explicit setting."""


@dataclasses.dataclass
class BuildOpts:
    router_folded: bool = None          # explicit per-candidate (per-shape override) config flag; required for the layer problems
    latency: object = None              # measured no-op launch floor (readers.measured.LatencyFloor) or None
    score_factor: dict = None           # ScoreModel.factor(shape) of this shape, or None
    score_note: str = ""
    achievable_basis: str = ""          # label of the achievable curve in use


def _blank():
    return {c: "" for c in COLUMNS}


def _verdict(clean, floor, total, tag):
    """-> (verdict text, gain us, gain pct of shape)"""
    gain = max(0.0, clean - floor)
    if floor > 0 and clean <= floor * (1 + OPTIMAL_TOL):
        return f"optimal ({(clean / floor - 1) * 100:+.1f}% vs floor)", 0.0 if clean <= floor else gain, \
            (0.0 if not total else 100 * (0.0 if clean <= floor else gain) / total)
    pct = 100 * gain / total if total else 0.0
    return f"time to gain {gain:.2f} us ({pct:.1f}% of shape)", gain, pct


def assign_floors(shape_obs, sf, router_folded=None):
    """Map each kernel of the shape to the floor components it carries.  -> (per-kernel info list, coverage dict)

    A role seen in more than one kernel (prefill's cuBLAS GEMMs, attention's fwd + combine) gets ONE group row that carries
    the role's floor; its members carry none.  Glue kernels split the activation traffic equally.  The router GEMM goes to the
    pooler kernel ONLY when the config says `router_folded_into_pooler: true` (explicit, never inferred); the run FAILS
    (ConfigError) when the flag contradicts the trace: folded but a separate router kernel exists, or not folded and no
    kernel (router, or prefill's dense group) carries the router."""
    prob = shape_obs.problem
    info = []
    for k in shape_obs.kernels:
        role, rsrc = role_of(k.name, prob)
        info.append(dict(obs=k, role=role, role_source=rsrc))
    roles = [i["role"] for i in info]
    has_router_kernel = "router" in roles
    need_router = "router" in sf.components and (sf.components["router"].nbytes or sf.components["router"].flops)
    if prob in F.LAYER_PROBLEMS and need_router:
        if router_folded is None:
            raise ConfigError(f"{shape_obs.candidate}: config key router_folded_into_pooler (true/false) is required for {prob}; "
                              "it is an explicit per-candidate setting, never inferred from the trace")
        where = f"shape {shape_id(shape_obs.case)}"
        if router_folded and has_router_kernel:
            raise ConfigError(f"router_folded_into_pooler is true but the trace of {where} has a separate router kernel "
                              f"({[short_name(i['obs'].name) for i in info if i['role'] == 'router']})")
        if router_folded and "pooler" not in roles and "dense_group" not in roles:
            raise ConfigError(f"router_folded_into_pooler is true but the trace of {where} has no pooler kernel to fold the router into")
        if not router_folded and not has_router_kernel and "dense_group" not in roles:
            raise ConfigError(f"router_folded_into_pooler is false but the trace of {where} has no router kernel "
                              "(and no dense group that carries it): the router GEMM would have no kernel")
    fold = bool(router_folded) and prob in F.LAYER_PROBLEMS
    comp_of = {}
    for r in set(roles):
        comps = list(ROLE_COMPONENTS.get(r, []))
        if r == "pooler" and fold and "router" in sf.components:
            comps.append("router")
        comp_of[r] = [c for c in comps if c in sf.components]
    n_glue = roles.count("glue")
    for i in info:
        r = i["role"]
        cnt = roles.count(r)
        i["comps"] = comp_of[r]
        i["share"] = 1.0 / n_glue if r == "glue" else 1.0
        i["group"] = (cnt > 1 and r not in ("glue", "unmapped"))
        i["note"] = ""
        if r == "pooler" and fold and "router" in sf.components:
            i["note"] = "router GEMM folded into the pooler kernel (config router_folded_into_pooler=true; trace has no separate router kernel)"
        if r == "aux":
            i["note"] = ("aux node (memset / zero-fill): no component of the reference formula; the floor sits on the main kernel, "
                         "so its whole time is a ceiling of what removing it would gain")
        if r == "unmapped":
            i["note"] = f"UNMAPPED kernel ({i['role_source']}): floor 0 until its role is added to roles.py"
    covered = {c for i in info for c in i["comps"]}
    cov = dict(missing=[c for c in sf.components if c not in covered and (sf.components[c].nbytes or sf.components[c].flops)],
               n_kernels=len(info))
    return info, cov


def unmapped_kernels(rows):
    """names of kernels whose role is `unmapped` (floor 0): the sample test and any caller must treat a non-empty list as a failure"""
    return [r["kernel"] for r in rows if r["role"] == "unmapped"]


def kernel_floor(sf, comps, share=1.0):
    b, f = sf.total(comps)
    return F.make_floor(b * share, f * share)


def _fill_floor(row, fl, note=""):
    row["bytes_floor_mb"] = fl.nbytes / 1e6
    row["flop_floor_gflop"] = fl.flops / 1e9
    row["byte_floor_nominal_us"] = fl.byte_us_nom
    row["flop_floor_nominal_us"] = fl.flop_us_nom
    row["byte_floor_achievable_us"] = fl.byte_us_ach
    row["flop_floor_achievable_us"] = fl.flop_us_ach
    row["floor_nominal_us"] = fl.floor_us_nom
    row["binding_nominal"] = fl.bind_nom
    row["floor_achievable_us"] = fl.floor_us_ach
    row["binding_achievable"] = fl.bind_ach
    row["achievable_bw_tbps"] = fl.ach_bw_tbps
    row["floor_note"] = note


def classify_floor(clean, fl, lat_us=None):
    """floor_kind (bytes / flops / latency / none) and the gain note of a row.  -> (floor to use, kind, note)

    A latency floor exists ONLY when a measured no-op launch floor `lat_us` is given; it then raises the ACHIEVABLE floor of the
    row (the nominal floor stays the hard reference limit).  Without it a row whose binding floor is < 10 % of its measured time is
    latency-bound: kind `none`, and its gain is marked a ceiling.  Nothing is invented."""
    fl = dataclasses.replace(fl)
    if lat_us is not None and lat_us > fl.floor_us_ach:
        fl.floor_us_ach, fl.bind_ach = lat_us, "latency"
        return fl, "latency", ""
    if clean is not None and clean > 0 and fl.floor_us_ach < LATENCY_FRAC * clean and lat_us is None:
        return fl, "none", CEILING_NOTE
    return fl, fl.bind_ach, ""


def _fill_verdicts(row, clean, fl, total, clean_b=None, note=""):
    row["excess_ratio_nominal"] = clean / fl.floor_us_nom if fl.floor_us_nom > 0 else ""
    row["excess_ratio_achievable"] = clean / fl.floor_us_ach if fl.floor_us_ach > 0 else ""
    row["verdict_nominal"], row["gain_nominal_us"], row["gain_nominal_pct_of_shape"] = _verdict(clean, fl.floor_us_nom, total, "nom")
    row["verdict_achievable"], row["gain_achievable_us"], row["gain_achievable_pct_of_shape"] = _verdict(clean, fl.floor_us_ach, total, "ach")
    if clean_b is not None:
        row["gain_rule_b_nominal_us"] = max(0.0, clean_b - fl.floor_us_nom)
    if note:
        row["verdict_nominal"] += f" [{note}]"
        row["verdict_achievable"] += f" [{note}]"
    row["gain_note"] = note


def _moe_cols(row, sf, comps, share, opts_note=True):
    """MoE byte floor basis columns (zz change 3): only rows whose kernel carries the moe component"""
    if "moe" not in comps or sf.moe_implied is None:
        return
    row["moe_floor_basis"] = sf.moe_basis
    row["touched_experts_used"] = sf.touched_used
    row["touched_experts_implied"] = sf.touched_implied
    row["touched_experts_actual"] = sf.touched_actual if sf.touched_actual is not None else ""
    b, _ = sf.total(comps)
    row["bytes_floor_implied_mb"] = (b - sf.components["moe"].nbytes + sf.moe_implied.nbytes) * share / 1e6


def moved_text(info, n):
    """Neighbour attribution of a time-moved row (the user's rule: time is moved, not removed; say from and to where).

    Rule A credits a PDL overlap to the predecessor, rule B to the successor.  So going from A to B, kernel n GAINS the time it
    overlaps with its predecessor (`overlap_us`) and LOSES the tail that runs inside its successor's window (`dur - rule B`):
    B - A = overlap_in - overlap_out.  The neighbours are the adjacent kernels of the replay (a deeper overlap, with a kernel
    before the predecessor, is attributed to the predecessor)."""
    obs = info[n]["obs"]
    nm = lambda i: f"{short_name(i['obs'].name)} [{i['role']}]"
    parts = []
    frm, to = obs.overlap_us or 0.0, obs.dur_us - obs.excl_b_us
    if n > 0 and frm >= MOVED_MIN_US:
        parts.append(f"+{frm:.2f} us from {nm(info[n - 1])} (rule B gives it to this kernel, rule A to the previous one)")
    if n + 1 < len(info) and to >= MOVED_MIN_US:
        parts.append(f"-{to:.2f} us to {nm(info[n + 1])} (rule B gives it to the next kernel, rule A keeps it here)")
    parts.append(f"net rule B - rule A {obs.excl_b_us - obs.excl_a_us:+.2f} us")
    return "; ".join(parts)


def build_shape(table, shape_obs, sf, phases=(), source_label="", opts=None):
    """-> (rows, total_row, coverage)"""
    opts = opts or BuildOpts()
    case = shape_obs.case
    sid = shape_id(case)
    tokens = case.get("batch", 1) * case.get("q_len", 1) if "batch" in case else case.get("bs", case.get("m", ""))
    has_node = all(k.excl_a_us is not None for k in shape_obs.kernels)
    info, cov = assign_floors(shape_obs, sf, opts.router_folded)
    # shape total = the replay span (nsys) or the judge median (profile)
    total = shape_obs.span_us if has_node else shape_obs.judge_median_us
    base = dict(table=table, problem=shape_obs.problem, candidate=shape_obs.candidate, shape=sid, tokens=tokens)
    base["_label"] = f"{case.get('load', sid)} {case.get('layer', '')}".strip()
    rows, kernel_rows = [], {}
    # group rows first
    groups = {}
    for i in info:
        if i["group"]:
            groups.setdefault(i["role"], []).append(i)

    def clean_of(obs):
        return obs.excl_a_us if has_node else obs.dur_us

    lat = opts.latency
    for n, i in enumerate(info):
        obs, role = i["obs"], i["role"]
        r = _blank()
        r.update(base)
        r.update(op_type="kernel", operation=f"kernel {short_name(obs.name)} [{role}]", kernel=short_name(obs.name), role=role,
                 role_source=i["role_source"], row_id=f"{table}|{sid}|k{n}")
        clean = clean_of(obs)
        r["clean_us"] = clean
        r["pct_of_shape_total"] = 100 * clean / total if total else ""
        r["clean_source"] = obs.source
        if not has_node:
            r["clean_pass"] = "judge profile pass, NOT clean: overlapping kernels include their wait"
        elif obs.pass_name == "clean event":
            r["clean_pass"] = "clean CUDA-graph event time of the unstamped arm (includes the launch ramp)"
        else:
            r["clean_pass"] = "nsys node trace, clean CUDA-graph replays; exclusive time, PDL rule A (overlap -> predecessor)"
        r["dur_us"] = obs.dur_us
        r["excl_rule_a_us"] = obs.excl_a_us if has_node else ""
        r["excl_rule_b_us"] = obs.excl_b_us if has_node else ""
        r["overlap_us"] = obs.overlap_us if has_node else ""
        if i["group"]:
            fl = F.make_floor(0, 0)
            _fill_floor(r, fl, f"floor carried by the group row 'group {role}'")
            r["verdict_nominal"] = r["verdict_achievable"] = "n/a (in group row)"
            r["gain_nominal_us"] = r["gain_achievable_us"] = ""
            r["floor_kind"] = "n/a (in group row)"
        else:
            fl0 = kernel_floor(sf, i["comps"], i["share"])
            lat_us = lat.us_for(obs.grid) if lat is not None else None
            fl, kind, gnote = classify_floor(clean, fl0, lat_us)
            note = "; ".join(x for x in (i["note"], f"components {','.join(i['comps']) or 'none'}" + (f" x1/{round(1/i['share'])}" if i["share"] != 1 else "")) if x)
            if "moe" in i["comps"] and sf.moe_basis:
                note += f"; MoE floor basis: {sf.moe_basis}"
            _fill_floor(r, fl, note)
            r["floor_kind"] = kind
            r["floor_latency_us"] = lat_us if lat_us is not None else ""
            _moe_cols(r, sf, i["comps"], i["share"])
            _fill_verdicts(r, clean, fl, total, obs.excl_b_us if has_node else None, gnote)
        if has_node:
            mv = pdl.moved_flag(obs.excl_a_us, obs.excl_b_us, MOVED_REL)
            r["time_moved"] = "YES" if mv else "no"
            r["time_moved_detail"] = (f"rule A {obs.excl_a_us:.2f} / rule B {obs.excl_b_us:.2f} us "
                                      f"({(obs.excl_b_us - obs.excl_a_us) / max(obs.excl_a_us, 1e-9) * 100:+.0f}%)")
            if mv:
                r["moved_to_from"] = moved_text(info, n)
        else:
            r["time_moved"] = "unknown"
            r["time_moved_detail"] = "no node trace for this source (judge profile): needs the FT-1/FT-2 nsys pass"
        rows.append(r)
        kernel_rows[n] = r

    for role, members in groups.items():
        g = _blank()
        g.update(base)
        clean = sum(clean_of(m["obs"]) for m in members)
        comps = members[0]["comps"]
        fl0 = kernel_floor(sf, comps)
        fl, kind, gnote = classify_floor(clean, fl0, None)
        g.update(op_type="group", operation=f"group {role}: {len(members)} kernels", kernel="+".join(short_name(m['obs'].name)[:24] for m in members),
                 role=role, role_source=members[0]["role_source"], row_id=f"{table}|{sid}|g-{role}")
        g["clean_us"] = clean
        g["pct_of_shape_total"] = 100 * clean / total if total else ""
        g["clean_source"] = members[0]["obs"].source
        g["clean_pass"] = "sum of the members' exclusive (rule A) time" if has_node else "sum of profiler GPU times, NOT clean"
        if has_node:
            g["excl_rule_a_us"] = clean
            g["excl_rule_b_us"] = sum(m["obs"].excl_b_us for m in members)
        gnotes = f"group floor: components {','.join(comps)}"
        if "moe" in comps and sf.moe_basis:
            gnotes += f"; MoE floor basis: {sf.moe_basis}"
        _fill_floor(g, fl, gnotes)
        g["floor_kind"] = kind
        _moe_cols(g, sf, comps, 1.0)
        _fill_verdicts(g, clean, fl, total, g["excl_rule_b_us"] if has_node else None, gnote)
        if has_node:
            mv = pdl.moved_flag(clean, g["excl_rule_b_us"], MOVED_REL)
            g["time_moved"] = "YES" if mv else "no"
            g["time_moved_detail"] = f"rule A {clean:.2f} / rule B {g['excl_rule_b_us']:.2f} us"
            if mv:
                g["moved_to_from"] = "group: neighbours outside the group are not tracked; see the member kernel rows"
        else:
            g["time_moved"] = "unknown"
        rows.append(g)

    # launch gaps (node traces only)
    if has_node:
        for n, i in enumerate(info):
            gap = i["obs"].gap_before_us
            if gap is not None and gap >= 0.05:
                r = _blank()
                r.update(base)
                r.update(op_type="gap", operation=f"launch gap before {short_name(i['obs'].name)}", kernel=short_name(i["obs"].name),
                         role="gap", phase=f"before {i['role']}", row_id=f"{table}|{sid}|gap{n}")
                r["clean_us"] = gap
                r["pct_of_shape_total"] = 100 * gap / total if total else ""
                r["clean_source"] = i["obs"].source
                r["clean_pass"] = "nsys node trace: idle time between the previous kernel's end and this start"
                fl, kind, gnote = classify_floor(gap, F.make_floor(0, 0), None)
                _fill_floor(r, fl, "floor 0: nothing to move (the measured graph-node launch floor, 0.59/0.66 us, is not applied here)")
                r["floor_kind"] = kind
                _fill_verdicts(r, gap, fl, total, gap, gnote)
                r["time_moved"] = "no"
                rows.append(r)

    # phases
    for p in sorted([p for p in phases], key=lambda p: p.order):
        krows = [kr for n, kr in kernel_rows.items() if info[n]["role"] == p.kernel_role and not info[n]["group"]
                 and (p.kernel_pos is None or shape_obs.kernels[n].pos == p.kernel_pos)]
        if not krows:
            continue
        kr = krows[0]
        r = _blank()
        r.update(base)
        r.update(op_type="phase", operation=f"{kr['kernel']} :: {p.phase}", kernel=kr["kernel"], role=p.kernel_role, phase=p.phase,
                 row_id=f"{table}|{sid}|{kr['row_id'].split('|')[-1]}|p{p.order}")
        r["role_source"] = kr["role_source"]
        r["phase_split_source"] = p.source
        r["phase_split_pass"] = f"{p.method}: {p.pass_name}" + (f"; {p.note}" if p.note else "") + \
            (f"; {SHARE_LABEL}" if p.method == "ncu_share" else "")
        r["time_moved"] = "n/a"
        kclean = kr["clean_us"]
        if p.method == "no_data":     # a kernel of a profiled shape that has NO phase data: explicit row, never silent
            r["clean_source"] = kr["clean_source"]
            r["clean_pass"] = "no phase data"
            r["verdict_nominal"] = r["verdict_achievable"] = NA_NODATA
            r["gain_nominal_us"] = r["gain_achievable_us"] = NA_NODATA
            r["floor_kind"] = "n/a (no phase data)"
            r["floor_note"] = p.note
        elif p.method == "stamps_aa_fail":    # FT-1 rule 8: the stamp A/A exceeds 1 % of the shape total: shown, not counted
            r["clean_us"] = p.us
            r["pct_of_shape_total"] = 100 * p.us / total if total else ""
            r["clean_source"] = p.source
            r["clean_pass"] = f"stamps (in-graph globaltimer), {p.pass_name}; NOT COUNTED (rule 8)"
            r["verdict_nominal"] = r["verdict_achievable"] = NA_RULE8
            r["gain_nominal_us"] = r["gain_achievable_us"] = NA_RULE8
            r["floor_kind"] = "n/a (stamp A/A above 1 %)"
            r["floor_note"] = p.note
        elif p.method == "stamps":
            fl0 = (F.make_floor(float(kr["bytes_floor_mb"]) * 1e6 * p.floor_frac["bytes"],
                                float(kr["flop_floor_gflop"]) * 1e9 * p.floor_frac["flops"])
                   if p.floor_frac else F.make_floor(0, 0))
            fl, kind, gnote = classify_floor(p.us, fl0, None)
            r["clean_us"] = p.us
            r["pct_of_shape_total"] = 100 * p.us / total if total else ""
            r["clean_source"] = p.source
            r["clean_pass"] = f"stamps (in-graph globaltimer), {p.pass_name}"
            _fill_floor(r, fl, "phase floor = kernel floor x phase share" if p.floor_frac else "floor 0: phase moves no weights")
            r["floor_kind"] = kind
            _fill_verdicts(r, p.us, fl, total, None, gnote)
        else:   # ncu share: descriptive only, no time-to-gain
            r["phase_share_pct"] = 100 * p.share
            r["phase_us_share_x_clean"] = p.share * kclean
            r["clean_source"] = kr["clean_source"]
            r["clean_pass"] = SHARE_LABEL + " (descriptive; phases overlap)"
            r["verdict_nominal"] = r["verdict_achievable"] = NA_SHARE
            r["gain_nominal_us"] = r["gain_achievable_us"] = NA_SHARE
            r["floor_kind"] = "n/a (share only)"
            r["floor_note"] = "no phase floor: a PC-sampling share is not a time"
        rows.append(r)

    # residual of a stamped kernel against its clean time (one per stamped kernel: decode stamps several kernels per shape)
    groups = {}
    for p in phases:
        if p.method == "stamps":
            groups.setdefault((p.kernel_role, p.kernel_pos), []).append(p)
    for gi, ((grole, gpos), stamped) in enumerate(groups.items()):
        kc = stamped[0].kernel_clean_us
        if kc is not None:
            r = _blank()
            r.update(base)
            s = sum(p.us for p in stamped)
            if len(groups) == 1:
                kname = kernel_rows and list(kernel_rows.values())[0]["kernel"]
            else:
                kname = next((kr["kernel"] for n, kr in kernel_rows.items() if info[n]["role"] == grole and not info[n]["group"]
                              and (gpos is None or shape_obs.kernels[n].pos == gpos)), grole)
            r.update(op_type="residual", operation=f"{kname} :: clean event time minus stamped window",
                     role=grole, phase="residual", row_id=f"{table}|{sid}|resid" + (f"{gi}" if len(groups) > 1 else ""))
            r["clean_us"] = kc - s
            r["clean_source"] = stamped[0].source
            r["clean_pass"] = "clean event time (unstamped arm) minus the stamped phases' sum"
            r["verdict_nominal"] = r["verdict_achievable"] = "n/a (measurement-basis residual: launch ramp, stamp overhead)"
            r["gain_nominal_us"] = r["gain_achievable_us"] = "n/a"
            r["floor_kind"] = "n/a"
            r["time_moved"] = "n/a"
            rows.append(r)

    tot = _total_row(table, shape_obs, sf, info, cov, kernel_rows, total, has_node, base, sid)
    _score_columns(rows, tot, opts)
    for r in rows + [tot]:
        r["achievable_basis"] = opts.achievable_basis if r["floor_achievable_us"] != "" else ""
    return rows, tot, cov


def _score_columns(rows, tot, opts):
    """Score-weighted extra columns (zz change 7): see tt/score.py for the formula and its citation"""
    f = opts.score_factor
    for r in rows + [tot]:
        r["score_note"] = (f"weights/times {opts.score_note}; formula {SCORE_CITE}" if f else opts.score_note)
    if not f:
        return
    for r in rows:
        r["score_weight"], r["score_load"], r["score_pct_per_us"], r["score_load_pct_per_us"] = f["weight"], f["load"], f["pct_per_us"], f["load_pct_per_us"]
        for tag in ("nominal", "achievable"):
            g = r[f"gain_{tag}_us"]
            if isinstance(g, (int, float)):
                r[f"gain_{tag}_score_pct"] = g * f["pct_per_us"]
    tot["score_weight"], tot["score_load"], tot["score_pct_per_us"], tot["score_load_pct_per_us"] = f["weight"], f["load"], f["pct_per_us"], f["load_pct_per_us"]


def _total_row(table, shape_obs, sf, info, cov, kernel_rows, total, has_node, base, sid):
    t = _blank()
    t.update(base)
    t.update(op_type="shape_total", operation="SHAPE TOTAL", row_id=f"{table}|{sid}|total")
    t["clean_us"] = total
    t["clean_source"] = shape_obs.source
    nsys = has_node and shape_obs.pass_name == "nsys"
    t["clean_pass"] = ("nsys replay span (first kernel start -> last kernel end), median of replays" if nsys
                       else "clean CUDA-graph event time (unstamped arm)" if has_node else "judge median (profile run)")
    # sum of per-kernel floors: bytes and FLOPs separately (their max is the reference bound), binding sum separately
    sel = [i for i in info if not i["group"]]
    tot_b = sum(kernel_floor(sf, i["comps"], i["share"]).nbytes for i in sel)
    tot_f = sum(kernel_floor(sf, i["comps"], i["share"]).flops for i in sel)
    groups = {i["role"] for i in info if i["group"]}
    for g in groups:
        fl = kernel_floor(sf, [i for i in info if i["role"] == g][0]["comps"])
        tot_b += fl.nbytes
        tot_f += fl.flops
    fl = F.make_floor(tot_b, tot_f)
    bind_sum = sum(kernel_floor(sf, i["comps"], i["share"]).floor_us_nom for i in sel)
    bind_sum += sum(kernel_floor(sf, [i for i in info if i["role"] == g][0]["comps"]).floor_us_nom for g in groups)
    _fill_floor(t, fl, "SUM of the per-kernel floors (bytes, FLOPs) of this shape; floor_nominal = max(sum bytes/BW, sum FLOPs/F) "
                       f"must equal the reference bound {sf.sol_ns / 1e3:.2f} us; sum of per-kernel binding floors {bind_sum:.2f} us")
    t["floor_kind"] = t["binding_nominal"]
    _moe_cols(t, sf, list(sf.components), 1.0)
    t["verdict_nominal"] = f"span - reference bound = {total - sf.sol_ns / 1e3:.2f} us ({100 * (total - sf.sol_ns / 1e3) / total:.1f}% of shape)"
    det = [f"reference bound (speed_of_light_ns) {sf.sol_ns / 1e3:.2f} us"]
    if shape_obs.judge_sol_us is not None:
        det.append(f"judge profile SOL {shape_obs.judge_sol_us:.2f} us")
    if shape_obs.clean_event_us is not None and nsys:
        dev = 100 * (shape_obs.span_us - shape_obs.clean_event_us) / shape_obs.clean_event_us
        det.append(f"clean event median {shape_obs.clean_event_us:.2f} us ({shape_obs.clean_event_src}); nsys span {dev:+.1f}% "
                   + ("-> OK (<= 3%)" if abs(dev) <= 3 else "-> SPLIT DISTORTED (> 3%)"))
    if nsys:
        det.append(f"nsys replays kept {shape_obs.n_replays}")
    if shape_obs.smi:
        s = shape_obs.smi
        det.append(f"smi busy-only SM clock median {s.get('busy_sm_mhz_median', '?')} MHz, SW-power-cap fraction "
                   f"{s.get('sw_power_cap_frac', float('nan')):.2f} ({s.get('file', '')})")
    if cov["missing"]:
        det.append("FLOOR COVERAGE GAP, components with no kernel: " + ",".join(cov["missing"]))
    det.extend(shape_obs.notes)
    det.extend(sf.assumptions)
    t["time_moved_detail"] = " | ".join(det)
    t["time_moved"] = ""
    t["_check"] = dict(sum_bytes=tot_b, sum_flops=tot_f, sol_ns=sf.sol_ns, sol_bytes_ns=sf.sol_bytes_ns, sol_flops_ns=sf.sol_flops_ns,
                       bind_sum_us=bind_sum, coverage_missing=cov["missing"], span_us=total,
                       moe_basis=sf.moe_basis, touched_used=sf.touched_used, touched_implied=sf.touched_implied, touched_actual=sf.touched_actual)
    return t


def sort_rows(rows, basis="nominal"):
    """time to gain, biggest first; rows without a numeric gain last, by clean time.  basis `nominal` (the default while the
    achievable floor is the job-0245 PLACEHOLDER) or `achievable` (once window B's measured stream-arm file is configured)."""
    col = {"nominal": "gain_nominal_us", "achievable": "gain_achievable_us"}[basis]

    def key(r):
        g = r[col]
        c = r["clean_us"] if isinstance(r["clean_us"], (int, float)) else 0.0
        return (0, -g, -c) if isinstance(g, (int, float)) else (1, 0, -c)
    return sorted(rows, key=key)
