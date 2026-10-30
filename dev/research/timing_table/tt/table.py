"""Row assembly: observations + floors -> the numeric table rows (dicts), verdicts, time-moved flags, sorting.

Every number in a row is copied from a reader or computed here; the free-text columns (why_lost / needed / how_to_cut) are
always left empty for the agents.
"""
from . import floors as F
from . import pdl
from .roles import ROLE_COMPONENTS, role_of, shape_id, short_name

OPTIMAL_TOL = 0.05          # <= 5 % over the binding floor = optimal
MOVED_REL = 0.10            # attribution change between PDL credit rules that sets the time-moved flag
NA_SHARE = "n/a (share only)"
FREE_TEXT = ["why_lost", "needed", "how_to_cut"]

COLUMNS = [
    "table", "problem", "candidate", "shape", "tokens", "op_type", "operation", "kernel", "role", "phase",
    "clean_us", "pct_of_shape_total", "clean_source", "clean_pass", "phase_split_source", "phase_split_pass",
    "phase_share_pct", "phase_us_share_x_clean",
    "dur_us", "excl_rule_a_us", "excl_rule_b_us", "overlap_us",
    "bytes_floor_mb", "flop_floor_gflop", "byte_floor_nominal_us", "flop_floor_nominal_us", "floor_nominal_us", "binding_nominal",
    "byte_floor_achievable_us", "flop_floor_achievable_us", "floor_achievable_us", "binding_achievable",
    "achievable_bw_tbps", "floor_note",
    "excess_ratio_nominal", "excess_ratio_achievable",
    "verdict_nominal", "gain_nominal_us", "gain_nominal_pct_of_shape", "gain_rule_b_nominal_us",
    "verdict_achievable", "gain_achievable_us", "gain_achievable_pct_of_shape",
    "time_moved", "time_moved_detail", "role_source", "row_id",
] + FREE_TEXT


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


def assign_floors(shape_obs, sf):
    """Map each kernel of the shape to the floor components it carries.  -> (per-kernel info list, coverage dict)

    A role seen in more than one kernel (prefill's cuBLAS GEMMs, attention's fwd + combine) gets ONE group row that carries
    the role's floor; its members carry none.  Glue kernels split the activation traffic equally.  The router GEMM is folded
    into the pooler kernel when the shape has no kernel with role 'router' (ASSUMPTION, printed in floor_note)."""
    prob = shape_obs.problem
    info = []
    for k in shape_obs.kernels:
        role, rsrc = role_of(k.name, prob)
        info.append(dict(obs=k, role=role, role_source=rsrc))
    roles = [i["role"] for i in info]
    router_explicit = "router" in roles
    comp_of = {}
    for r in set(roles):
        comps = list(ROLE_COMPONENTS.get(r, []))
        if r == "pooler" and not router_explicit and "router" in sf.components:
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
        if r == "pooler" and not router_explicit and "router" in sf.components:
            i["note"] = "router GEMM folded into the pooler kernel (ASSUMPTION: no separate router kernel in this trace)"
        if r == "unmapped":
            i["note"] = f"UNMAPPED kernel ({i['role_source']}): floor 0 until its role is added to roles.py"
    covered = {c for i in info for c in i["comps"]}
    cov = dict(missing=[c for c in sf.components if c not in covered and (sf.components[c].nbytes or sf.components[c].flops)],
               n_kernels=len(info))
    return info, cov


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


def _fill_verdicts(row, clean, fl, total, clean_b=None):
    row["excess_ratio_nominal"] = clean / fl.floor_us_nom if fl.floor_us_nom > 0 else ""
    row["excess_ratio_achievable"] = clean / fl.floor_us_ach if fl.floor_us_ach > 0 else ""
    row["verdict_nominal"], row["gain_nominal_us"], row["gain_nominal_pct_of_shape"] = _verdict(clean, fl.floor_us_nom, total, "nom")
    row["verdict_achievable"], row["gain_achievable_us"], row["gain_achievable_pct_of_shape"] = _verdict(clean, fl.floor_us_ach, total, "ach")
    if clean_b is not None:
        row["gain_rule_b_nominal_us"] = max(0.0, clean_b - fl.floor_us_nom)


def build_shape(table, shape_obs, sf, phases=(), source_label=""):
    """-> (rows, total_row, coverage)"""
    case = shape_obs.case
    sid = shape_id(case)
    tokens = case.get("batch", 1) * case.get("q_len", 1) if "batch" in case else case.get("bs", case.get("m", ""))
    has_node = all(k.excl_a_us is not None for k in shape_obs.kernels)
    info, cov = assign_floors(shape_obs, sf)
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
        else:
            fl = kernel_floor(sf, i["comps"], i["share"])
            note = "; ".join(x for x in (i["note"], f"components {','.join(i['comps']) or 'none'}" + (f" x1/{round(1/i['share'])}" if i["share"] != 1 else "")) if x)
            _fill_floor(r, fl, note)
            _fill_verdicts(r, clean, fl, total, obs.excl_b_us if has_node else None)
        if has_node:
            mv = pdl.moved_flag(obs.excl_a_us, obs.excl_b_us, MOVED_REL)
            r["time_moved"] = "YES" if mv else "no"
            r["time_moved_detail"] = (f"rule A {obs.excl_a_us:.2f} / rule B {obs.excl_b_us:.2f} us "
                                      f"({(obs.excl_b_us - obs.excl_a_us) / max(obs.excl_a_us, 1e-9) * 100:+.0f}%)")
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
        fl = kernel_floor(sf, comps)
        g.update(op_type="group", operation=f"group {role}: {len(members)} kernels", kernel="+".join(short_name(m['obs'].name)[:24] for m in members),
                 role=role, role_source=members[0]["role_source"], row_id=f"{table}|{sid}|g-{role}")
        g["clean_us"] = clean
        g["pct_of_shape_total"] = 100 * clean / total if total else ""
        g["clean_source"] = members[0]["obs"].source
        g["clean_pass"] = "sum of the members' exclusive (rule A) time" if has_node else "sum of profiler GPU times, NOT clean"
        if has_node:
            g["excl_rule_a_us"] = clean
            g["excl_rule_b_us"] = sum(m["obs"].excl_b_us for m in members)
        _fill_floor(g, fl, f"group floor: components {','.join(comps)}")
        _fill_verdicts(g, clean, fl, total, g["excl_rule_b_us"] if has_node else None)
        if has_node:
            mv = pdl.moved_flag(clean, g["excl_rule_b_us"], MOVED_REL)
            g["time_moved"] = "YES" if mv else "no"
            g["time_moved_detail"] = f"rule A {clean:.2f} / rule B {g['excl_rule_b_us']:.2f} us"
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
                fl = F.make_floor(0, 0)
                _fill_floor(r, fl, "floor 0: nothing to move (the measured graph-node launch floor, 0.59/0.66 us, is not applied here)")
                _fill_verdicts(r, gap, fl, total, gap)
                r["time_moved"] = "no"
                rows.append(r)

    # phases
    for p in sorted([p for p in phases], key=lambda p: p.order):
        krows = [kr for n, kr in kernel_rows.items() if info[n]["role"] == p.kernel_role and not info[n]["group"]]
        if not krows:
            continue
        kr = krows[0]
        r = _blank()
        r.update(base)
        r.update(op_type="phase", operation=f"{kr['kernel']} :: {p.phase}", kernel=kr["kernel"], role=p.kernel_role, phase=p.phase,
                 row_id=f"{table}|{sid}|{kr['row_id'].split('|')[-1]}|p{p.order}")
        r["role_source"] = kr["role_source"]
        r["phase_split_source"] = p.source
        r["phase_split_pass"] = f"{p.method}: {p.pass_name}" + (f"; {p.note}" if p.note else "")
        r["time_moved"] = "n/a"
        kclean = kr["clean_us"]
        if p.method == "stamps":
            fl = (F.make_floor(float(kr["bytes_floor_mb"]) * 1e6 * p.floor_frac["bytes"],
                               float(kr["flop_floor_gflop"]) * 1e9 * p.floor_frac["flops"])
                  if p.floor_frac else F.make_floor(0, 0))
            r["clean_us"] = p.us
            r["pct_of_shape_total"] = 100 * p.us / total if total else ""
            r["clean_source"] = p.source
            r["clean_pass"] = f"stamps (in-graph globaltimer), {p.pass_name}"
            _fill_floor(r, fl, "phase floor = kernel floor x phase share" if p.floor_frac else "floor 0: phase moves no weights")
            _fill_verdicts(r, p.us, fl, total)
        else:   # ncu share: descriptive only, no time-to-gain
            r["phase_share_pct"] = 100 * p.share
            r["phase_us_share_x_clean"] = p.share * kclean
            r["clean_source"] = kr["clean_source"]
            r["clean_pass"] = "ncu-proportion x clean kernel time (descriptive; phases overlap)"
            r["verdict_nominal"] = r["verdict_achievable"] = NA_SHARE
            r["gain_nominal_us"] = r["gain_achievable_us"] = NA_SHARE
            r["floor_note"] = "no phase floor: a PC-sampling share is not a time"
        rows.append(r)

    # residual of a stamped kernel against its clean time
    stamped = [p for p in phases if p.method == "stamps"]
    if stamped:
        kc = stamped[0].kernel_clean_us
        if kc is not None:
            r = _blank()
            r.update(base)
            s = sum(p.us for p in stamped)
            r.update(op_type="residual", operation=f"{kernel_rows and list(kernel_rows.values())[0]['kernel']} :: clean event time minus stamped window",
                     role=stamped[0].kernel_role, phase="residual", row_id=f"{table}|{sid}|resid")
            r["clean_us"] = kc - s
            r["clean_source"] = stamped[0].source
            r["clean_pass"] = "clean event time (unstamped arm) minus the stamped phases' sum"
            r["verdict_nominal"] = r["verdict_achievable"] = "n/a (measurement-basis residual: launch ramp, stamp overhead)"
            r["gain_nominal_us"] = r["gain_achievable_us"] = "n/a"
            r["time_moved"] = "n/a"
            rows.append(r)

    tot = _total_row(table, shape_obs, sf, info, cov, kernel_rows, total, has_node, base, sid)
    return rows, tot, cov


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
                       bind_sum_us=bind_sum, coverage_missing=cov["missing"], span_us=total)
    return t


def sort_rows(rows):
    """time to gain (nominal floor), biggest first; rows without a numeric gain last, by clean time"""
    def key(r):
        g = r["gain_nominal_us"]
        c = r["clean_us"] if isinstance(r["clean_us"], (int, float)) else 0.0
        return (0, -g, -c) if isinstance(g, (int, float)) else (1, 0, -c)
    return sorted(rows, key=key)
