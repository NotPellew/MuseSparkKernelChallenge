"""FT-1 nsys analysis (CPU): per-kernel spans, exclusive time under BOTH PDL credit rules, gaps, overlap.
Generalises dev/research/d0_2026-10-30/d0_chain.py to every problem, shape and side.

Input: nsys `stats --report cuda_gpu_trace --format csv` (columns 'Start (ns)', 'Duration (ns)', 'GrdX', 'Name') and the
driver's plan JSON (segments delimited by `_ft1_marker` kernels whose grid x = the segment code). Within a segment,
each `_replica_flush` kernel starts a replay; the replay = every kernel after it up to the next flush / end marker.

Attribution (per replay, exact partition of the replay span = first kernel start .. last kernel end):
  every instant is either idle (a GAP, credited to the kernel that starts after it) or covered by >= 1 kernel;
  rule A credits a covered instant to the EARLIEST-started active kernel (PDL overlap -> the predecessor, = d0 rule A);
  rule B credits it to the LATEST-started active kernel (PDL overlap -> the successor, = d0 rule B).
  So sum(excl_A) + sum(gaps) = sum(excl_B) + sum(gaps) = span, for every replay (unit-tested).
  overlap_i = time kernel i runs while an earlier-started kernel is still running (its PDL pre-wait window, mostly).
Replays whose kernel-name sequence differs from the segment's most common sequence are dropped (counted).
"""
from __future__ import annotations

import collections
import csv
import re
import statistics as st

FLUSH = "_replica_flush"
MARK = "_ft1_marker"


def read_trace(path):
    """-> [(start_ns, end_ns, name, grid_x)] sorted by start"""
    out = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                s, d = int(float(r["Start (ns)"])), int(float(r["Duration (ns)"]))
            except (KeyError, ValueError):
                continue
            name = r.get("Name", "")
            if not name or r.get("GrdX") in (None, ""):
                continue   # memcpy / memset rows have no grid
            gx = int(float(r["GrdX"]))
            out.append((s, s + d, name, gx))
    out.sort()
    return out


def split_segments(rows, plan):
    """plan segments -> {seg: [replay kernel lists]}; without markers (old traces): one segment 0 of all replays"""
    by_seg = {}
    if not any(MARK in n for _, _, n, _ in rows):
        segs = {0: rows}
    else:
        segs, cur = {}, None
        begin = {p["begin"]: p["seg"] for p in plan}
        end = {p["end"]: p["seg"] for p in plan}
        for k in rows:
            if MARK in k[2]:
                if k[3] in begin:
                    cur = begin[k[3]]
                    segs[cur] = []
                elif k[3] in end:
                    cur = None
                continue
            if cur is not None:
                segs[cur].append(k)
    for sg, ks in segs.items():
        reps, cur = [], None
        for k in ks:
            if FLUSH in k[2]:
                cur = []
                reps.append(cur)
            elif cur is not None:
                cur.append(k)
        by_seg[sg] = [sorted(r) for r in reps if r]
    return by_seg


def attribute(rep):
    """rep: [(s, e, name, gx)] sorted by start -> per kernel dict(dur, exA, exB, gap, ovl) in ns, span"""
    n = len(rep)
    t0, t1 = rep[0][0], max(k[1] for k in rep)
    pts = sorted({k[0] for k in rep} | {k[1] for k in rep})
    exA, exB, gap, ovl = [0] * n, [0] * n, [0] * n, [0] * n
    for a, b in zip(pts, pts[1:]):
        if b <= a:
            continue
        act = [i for i, k in enumerate(rep) if k[0] <= a and k[1] >= b]
        if not act:
            nxt = next(i for i, k in enumerate(rep) if k[0] >= b)   # the kernel that starts after the idle span
            gap[nxt] += b - a
            continue
        exA[min(act)] += b - a
        exB[max(act)] += b - a
        for i in act:
            if any(j < i for j in act):
                ovl[i] += b - a
    out = [{"name": k[2], "dur": k[1] - k[0], "exA": exA[i], "exB": exB[i], "gap": gap[i], "ovl": ovl[i],
            "start": k[0] - t0, "end": k[1] - t0} for i, k in enumerate(rep)]
    return out, t1 - t0


def segment_stats(reps):
    """median over the replays with the modal kernel sequence -> dict(names, kernels [per position medians, us], span_us,
    used, dropped)"""
    if not reps:
        return None
    seqs = collections.Counter(tuple(k[2] for k in r) for r in reps)
    mode = seqs.most_common(1)[0][0]
    use = [r for r in reps if tuple(k[2] for k in r) == mode]
    per = [attribute(r) for r in use]
    ks = []
    for i, nm in enumerate(mode):
        col = lambda f: st.median(p[0][i][f] for p in per) / 1e3   # noqa: E731
        ks.append({"pos": i, "name": nm, **{f: col(f) for f in ("dur", "exA", "exB", "gap", "ovl", "start", "end")}})
    spans = [p[1] / 1e3 for p in per]
    return {"names": list(mode), "kernels": ks, "span_us": st.median(spans), "span_p10": sorted(spans)[len(spans) // 10],
            "used": len(use), "dropped": len(reps) - len(use)}


# ------------------------------------------------------------------------------------------------ roles
ATTN = re.compile(r"attn_kernel|attn_fwd|attn_combine|flash|fmha|mha_|decode_attention|paged_attention|merge_state", re.I)
MOE = re.compile(r"moe_fused|fused_moe|marlin|moe_|expert", re.I)
GEMM = re.compile(r"sk2_kernel|nvjet|gemm|qb_kernel|ol_projection|rl_early|cutlass|sm90_xmma|splitKreduce|matmul", re.I)


def short(name: str) -> str:
    n = name.replace("void ", "").replace("(anonymous namespace)::", "").replace("<unnamed>::", "")
    m = re.match(r"sk2_kernel<\(int\)(\d+), \(int\)(\d+), \(int\)(\d+), \(int\)(\d+), \(int\)(\d+), \(int\)(\d+)", n)
    if m:
        return "sk2<" + ",".join(m.groups()) + ">"
    m = re.match(r"sk2_kernel<([-\d, ]+?), (?:true|false|\(bool\))", n)
    if m:
        return "sk2<" + ",".join(x.strip() for x in m.group(1).split(",")[:6]) + ">"
    return re.split(r"[<(]", n, maxsplit=1)[0][:40] if not n.startswith("_") else n.split("(")[0][:40]


def sk2_sig(name: str):
    nums = re.findall(r"-?\d+", name.split("<", 1)[1]) if "<" in name else []
    return tuple(int(x) for x in nums[2:6]) if len(nums) >= 6 else None


def roles(pkey: str, names: list[str], T: int, side: str = "") -> list[str]:
    """kernel role per position (in-graph order). decode: by position relative to attention and the MoE (qkv before
    attention; first projection after attention = o; the rest before the MoE = pooler+router, split when an sk2 router
    instance (signature 1,1,8,1) or rl_ projection is separate; after the MoE = unpooler); T > 32 projections =
    dense_group. Glue = the triton '_' kernels (_boundary*, _route*). SGLang: attention / experts / dense / other."""
    out = []
    if side == "sglang":
        for n in names:
            out.append("attention" if ATTN.search(n) else "experts" if MOE.search(n) and pkey != "attn"
                       else "dense" if GEMM.search(n) else "other")
        return out
    if pkey == "moe":
        return ["moe" if MOE.search(n) else "other" for n in names]
    if pkey == "attn":
        return ["attention" if ATTN.search(n) else "other" for n in names]
    ia = next((i for i, n in enumerate(names) if ATTN.search(n)), None)
    im = next((i for i, n in enumerate(names) if "moe_fused" in n or "fused_moe" in n), None)
    mid = []
    for i, n in enumerate(names):
        if im is not None and i == im:
            out.append("experts")
        elif ATTN.search(n):
            out.append("attention")
        elif short(n).startswith("_") or not GEMM.search(n):
            out.append("glue")
        elif T > 32:
            out.append("dense_group")
        elif ia is not None and i < ia:
            out.append("qkv")
        elif im is not None and i > im:
            out.append("unpooler")
        else:
            out.append("?mid")
            mid.append(i)
    if mid:
        out[mid[0]] = "o"
        rest = mid[1:]
        if len(rest) == 1:
            out[rest[0]] = "pooler+router"
        elif len(rest) >= 2:
            rtr = [i for i in rest if sk2_sig(names[i]) == (1, 1, 8, 1) or "rl_" in names[i]]
            if len(rtr) == 1:
                for i in rest:
                    out[i] = "router" if i == rtr[0] else "pooler"
                if sum(1 for i in rest if out[i] == "pooler") > 1:
                    for i in rest:
                        out[i] = "pooler+router"
            else:
                for i in rest:
                    out[i] = "pooler+router"
    return out


def read_sqlite(path):
    """kernels from an nsys sqlite export (CUPTI_ACTIVITY_KIND_KERNEL, demangled names) -> same rows as read_trace"""
    import sqlite3
    con = sqlite3.connect(path)
    q = ("SELECT k.start, k.end, s.value, k.gridX FROM CUPTI_ACTIVITY_KIND_KERNEL k "
         "JOIN StringIds s ON s.id = k.demangledName ORDER BY k.start")
    rows = [(int(a), int(b), str(n), int(g)) for a, b, n, g in con.execute(q)]
    con.close()
    return rows
