"""The grouped 'agent table': one row per kernel-phase ACROSS shapes (per-shape numbers in columns) plus an own row for a
shape that (a) changes the binding floor (bytes vs FLOPs) against the group's usual one, (b) has an excess ratio > 2x the
group's median, (c) carries the time-moved flag, or (d) is in the table's top 10 by µs to gain."""
import statistics

from .table import FREE_TEXT

GROUP_OPS = ("kernel", "group", "gap", "phase", "residual")
PER_SHAPE = ("us", "floor_nom_us", "ratio_nom", "gain_nom_us")
MAX_KERNEL_NAMES = 3


def _sum(vals):
    v = [x for x in vals if _num(x) is not None]
    return sum(v) if v else ""


def kernel_names(members, limit=MAX_KERNEL_NAMES):
    """distinct kernel names of a group's members, in first-seen order (F1: the agent table must name the kernel)"""
    names = []
    for m in members:
        k = m.get("kernel", "")
        if k and k not in names:
            names.append(k)
    return " | ".join(names[:limit]) + (f" | (+{len(names) - limit} more)" if len(names) > limit else "")


def _num(v):
    return v if isinstance(v, (int, float)) else None


def group_key(r):
    return (r["problem"], r["candidate"], r["op_type"], r["role"], r["phase"])


def agent_table(rows, top_n=10, basis="nominal"):
    """rows: numeric-table rows of ONE candidate (any order). -> (agent rows, shape label order)"""
    rows = [r for r in rows if r["op_type"] in GROUP_OPS]
    labels = []
    for r in rows:
        if r["_label"] not in labels:
            labels.append(r["_label"])
    ranked = sorted((r for r in rows if _num(r["gain_nominal_us"]) is not None), key=lambda r: -r["gain_nominal_us"])
    top = {r["row_id"] for r in ranked[:top_n]}
    groups = {}
    for r in rows:
        groups.setdefault(group_key(r), []).append(r)
    out = []
    for gk, members in groups.items():
        ratios = [m["excess_ratio_nominal"] for m in members if _num(m["excess_ratio_nominal"]) is not None]
        med = statistics.median(ratios) if ratios else None
        binds = [m["binding_nominal"] for m in members if m["binding_nominal"] not in ("", "none")]
        mode = max(set(binds), key=binds.count) if binds else None
        g = dict(row_kind="GROUP", problem=gk[0], candidate=gk[1], op_type=gk[2], role=gk[3], phase=gk[4], shape="(all shapes)",
                 n_shapes=len(members), own_row_reason="")
        g["kernel"] = kernel_names(members)
        for lab in labels:
            # a shape can hold several kernels of one role (e.g. the two glue kernels): the GROUP cell is their SUM, the kernels
            # are told apart in the SHAPE rows' `kernel` column
            ms = [x for x in members if x["_label"] == lab]
            us, fl = _sum(m["clean_us"] for m in ms), _sum(m["floor_nominal_us"] for m in ms)
            g[f"us@{lab}"] = us
            g[f"floor_nom_us@{lab}"] = fl
            g[f"ratio_nom@{lab}"] = (us / fl if _num(us) is not None and _num(fl) else "")
            g[f"gain_nom_us@{lab}"] = _sum(m["gain_nominal_us"] for m in ms)
        gains = [_num(m["gain_nominal_us"]) for m in members if _num(m["gain_nominal_us"]) is not None]
        g["gain_nom_sum_us"] = sum(gains) if gains else ""
        g["ratio_nom_median"] = med if med is not None else ""
        g["binding_modes"] = ",".join(sorted({_bind_label(m) for m in members if _bind_label(m) not in ("",)}))
        g["floor_kinds"] = ",".join(sorted({m.get("floor_kind", "") for m in members if m.get("floor_kind", "")}))
        g["floor_note"] = " | ".join(sorted({m.get("floor_note", "") for m in members if m.get("floor_note", "")}))
        g["gain_ach_sum_us"] = _sum(m["gain_achievable_us"] for m in members) if members and "gain_achievable_us" in members[0] else ""
        g["gain_nom_score_pct_sum"] = _sum(m.get("gain_nominal_score_pct", "") for m in members)
        g["time_moved_shapes"] = ",".join(dict.fromkeys(m["_label"] for m in members if m["time_moved"] == "YES"))
        g["sources"] = " ; ".join(sorted({m["phase_split_source"] or m["clean_source"] for m in members}))
        g["unit_source_note"] = members[0]["clean_pass"] if len({m["clean_pass"] for m in members}) == 1 else "mixed (see numeric table)"
        for t in FREE_TEXT:
            g[t] = ""
        out.append(g)
        # own rows
        for m in members:
            why = []
            if mode and m["binding_nominal"] not in ("", "none") and m["binding_nominal"] != mode:
                why.append(f"binding floor changes ({mode}->{m['binding_nominal']})")
            if med and _num(m["excess_ratio_nominal"]) is not None and m["excess_ratio_nominal"] > 2 * med:
                why.append(f"excess ratio {m['excess_ratio_nominal']:.2f} > 2x group median {med:.2f}")
            if m["time_moved"] == "YES":
                why.append("time-moved flag (" + m["time_moved_detail"] + ")")
            if m["row_id"] in top:
                why.append("top-%d by µs to gain" % top_n)
            if why:
                s = dict(row_kind="SHAPE", problem=gk[0], candidate=gk[1], op_type=gk[2], role=gk[3], phase=gk[4], shape=m["shape"],
                         n_shapes=1, own_row_reason="; ".join(why), kernel=m.get("kernel", ""))
                for lab in labels:
                    for c in PER_SHAPE:
                        s[f"{c}@{lab}"] = ""
                s[f"us@{m['_label']}"] = m["clean_us"]
                s[f"floor_nom_us@{m['_label']}"] = m["floor_nominal_us"]
                s[f"ratio_nom@{m['_label']}"] = m["excess_ratio_nominal"]
                s[f"gain_nom_us@{m['_label']}"] = m["gain_nominal_us"]
                s["gain_nom_sum_us"] = m["gain_nominal_us"]
                s["gain_ach_sum_us"] = m.get("gain_achievable_us", "")
                s["gain_nom_score_pct_sum"] = m.get("gain_nominal_score_pct", "")
                s["ratio_nom_median"] = med if med is not None else ""
                s["binding_modes"] = _bind_label(m)
                s["floor_kinds"] = m.get("floor_kind", "")
                s["floor_note"] = m.get("floor_note", "")
                s["time_moved_shapes"] = m["_label"] if m["time_moved"] == "YES" else ""
                s["moved_to_from"] = m.get("moved_to_from", "")
                s["sources"] = m["phase_split_source"] or m["clean_source"]
                s["unit_source_note"] = m["clean_pass"]
                for t in FREE_TEXT:
                    s[t] = ""
                out.append(s)
    sumcol = {"nominal": "gain_nom_sum_us", "achievable": "gain_ach_sum_us"}[basis]

    def key(r):
        g = r[sumcol]
        return (0, -g) if isinstance(g, (int, float)) else (1, 0)
    # groups by summed gain; each GROUP row is followed by its SHAPE rows
    order = {}
    for r in out:
        if r["row_kind"] == "GROUP":
            order[(r["problem"], r["candidate"], r["op_type"], r["role"], r["phase"])] = key(r)
    out.sort(key=lambda r: (order[(r["problem"], r["candidate"], r["op_type"], r["role"], r["phase"])], r["row_kind"] != "GROUP"))
    return out, labels


def _bind_label(m):
    """G1 (KernelLab zza): the agents must see the SAME floor status as the numeric table. A row whose floor_kind is `none`
    (latency-bound, no measured latency floor) or `latency` is labelled by that kind, never by its nominal byte binding."""
    fk = m.get("floor_kind", "")
    if fk == "none":
        return "none (ceiling)"
    if fk == "latency":
        return "latency"
    return m["binding_nominal"]


def agent_columns(labels):
    cols = ["row_kind", "problem", "candidate", "op_type", "role", "phase", "kernel", "shape", "n_shapes", "own_row_reason"]
    for lab in labels:
        cols += [f"{c}@{lab}" for c in PER_SHAPE]
    return cols + ["gain_nom_sum_us", "gain_ach_sum_us", "gain_nom_score_pct_sum", "ratio_nom_median", "binding_modes", "floor_kinds", "floor_note",
                   "time_moved_shapes",
                   "moved_to_from", "sources", "unit_source_note"] + FREE_TEXT
