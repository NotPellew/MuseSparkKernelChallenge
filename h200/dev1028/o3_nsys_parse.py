"""O3 parser -- inter-kernel gaps, idle time and PDL overlap per decode shape, from an nsys CSV.

Input: `nsys stats --report cuda_gpu_trace --format csv` of the report o3_decode_timeline.py produced
(every replay = one L2-flush kernel followed by the graph's kernels).

Segmentation: the marker kernel `dev1028_marker` with grid = shape index + 1 delimiters the shapes;
inside a shape every `_replica_flush` row starts a replay. If the trace has no marker rows (e.g. an
older report, or a triton without a named kernel) the parser falls back to the flush rows alone,
chunking them by the manifest's replay count.

Per replay (span = last end - first start, all streams):
  busy    = union length of the kernel intervals (what the GPU was actually doing)
  idle    = span - busy            <- real launch gaps the judge's profile cannot show
  overlap = sum(durations) - busy  <- concurrent kernels (PDL / separately-streamed work)
Gaps are attributed to the pair (kernel that ended, kernel that started); the largest median gap is
what a fusion round should attack first.

usage: python o3_nsys_parse.py --csv TRACE.csv --manifest o3_manifest.json [--min-gap 0.5] [--json out.json]
Prints the tables and one DECISION line; exit 0.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

MARK = "dev1028_marker"
FLUSH = "_replica_flush"
GATE = "spin_kernel"  # replica_core.Timer's gate (torch.cuda._sleep); before the flush, not part of the replay

# What the candidate's `kernel_fn` launches. Anything else in the chunk (`native::*` from make_input,
# [CUDA memcpy*], [CUDA memset], cub/radix_sort, the gate, the f64 reference) belongs to the capture /
# input-generation tail that follows the last replay of a shape -- leaving it in produced the bogus
# "at::native::vectorized_elementwise_kernel -> [CUDA memcpy Device-to-Host] 644.26 us" gap.
OURS = ("lsk::lsk_kernel", "lskc::", "lzk::", "moe::", "sl::sl_kernel", "sl::sl_merge", "wv8::", "wv9",
        "c1::", "bnd::", "_skinny_kernel", "_routing", "_row_norm_kernel", "_attn_boundary_kernel",
        "_ffn_boundary_kernel", "_post_expert_kernel", "_l2pf_experts_kernel", "_pf_rows_kernel",
        "_c1_kernel", "_qkv_post_kernel", "mkw", "triton_", "flash::", "nvjet_", "cublasLt::",
        "sm80_xmma_gemm", "gemv")
EXCLUDE = ("native::", "[CUDA memcpy", "[CUDA memset", "_replica_flush", "dev1028_marker", "spin_kernel",
           "radix_sort", "scan::", "select::", "reduce::", "cub::", "cutlass::", "marlin",
           "std::enable_if", "sm90_xmma", "reference")


def is_ours(name: str) -> bool:
    return not any(x in name for x in EXCLUDE) and any(o in name for o in OURS)


def body(rows: list["Ev"]) -> list["Ev"]:
    """The replay proper: our kernels, plus an in-graph torch node only when it sits between two of ours.
    Stops at the gate and at the next shape's make_input / capture warm-up calls."""
    out = []
    for q, e in enumerate(rows):
        if is_ours(e.name):
            out.append(e)
            continue
        nxt = rows[q + 1] if q + 1 < len(rows) else None
        if out and nxt is not None and is_ours(nxt.name):
            out.append(e)
            continue
        break
    return out


def log(*a):
    print(*a, flush=True)


class Ev:
    __slots__ = ("t0", "dur", "name", "strm", "grd")

    def __init__(self, t0: int, dur: int, name: str, strm: str, grd: int):
        self.t0, self.dur, self.name, self.strm, self.grd = t0, dur, name, strm, grd

    @property
    def end(self) -> int:
        return self.t0 + self.dur


def kind(name: str) -> str:
    n = name[5:] if name.startswith("void ") else name
    for sep in ("<", "("):
        n = n.split(sep)[0]
    return n.strip()


def load(path: Path) -> list[Ev]:
    evs = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            name = (r.get("Name") or "").strip()
            if not name:
                continue
            try:
                t0, dur = int(r["Start (ns)"]), int(r["Duration (ns)"])
            except (KeyError, TypeError, ValueError):
                continue
            try:
                grd = int(r.get("GrdX") or 0)
            except ValueError:
                grd = 0
            evs.append(Ev(t0, dur, name, (r.get("Strm") or "").strip(), grd))
    return evs


def group(evs: list[Ev], nlabels: int, reps: int) -> list[tuple[int, list[Ev]]]:
    """[(shape index, events after its marker)]; marker grid wins, flush chunking is the fallback."""
    marks = [(i, e) for i, e in enumerate(evs) if MARK in e.name]
    out = []
    if marks:
        for k, (i, e) in enumerate(marks):
            end = marks[k + 1][0] if k + 1 < len(marks) else len(evs)
            idx = (e.grd - 1) if 1 <= e.grd <= nlabels else k
            out.append((idx, evs[i + 1:end]))
        return out
    fi = [i for i, e in enumerate(evs) if FLUSH in e.name]
    if not fi:
        return []
    starts = fi[1:] if len(fi) > 1 else fi  # fi[0] = Timer.__init__'s flush, before any replay
    for j, s in enumerate(starts):
        end = starts[j + 1] if j + 1 < len(starts) else len(evs)
        out.append((j // max(reps, 1), evs[s:end]))
    return out


def replays(group_evs: list[Ev]) -> list[list[Ev]]:
    """Split one shape's events at every flush kernel; drop gate / flush / marker rows from the bodies."""
    out, cur = [], None
    for e in group_evs:
        if FLUSH in e.name:
            if cur:
                out.append(cur)
            cur = []
            continue
        if cur is not None and GATE not in e.name and MARK not in e.name:
            cur.append(e)
    if cur:
        out.append(cur)
    out = [b for b in (body(c) for c in out) if b]
    if not out:  # no flush rows at all: treat the shape as one long replay
        b = body([e for e in group_evs if GATE not in e.name and MARK not in e.name])
        out = [b] if b else []
    return out


def merge(kers: list[Ev]) -> list[list[int]]:
    iv = sorted((e.t0, e.end) for e in kers)
    m: list[list[int]] = []
    for a, b in iv:
        if m and a <= m[-1][1]:
            m[-1][1] = max(m[-1][1], b)
        else:
            m.append([a, b])
    return m


def stat(kers: list[Ev]) -> dict:
    lo, hi = min(e.t0 for e in kers), max(e.end for e in kers)
    m = merge(kers)
    busy = sum(b - a for a, b in m)
    gaps = []
    for k in range(len(m) - 1):
        g = m[k + 1][0] - m[k][1]
        if g <= 0:
            continue
        pv = next((e for e in kers if e.end == m[k][1]), None)
        nx = next((e for e in kers if e.t0 == m[k + 1][0]), None)
        gaps.append({"prev": kind(pv.name) if pv else "?", "next": kind(nx.name) if nx else "?",
                     "gap_us": g / 1e3})
    return {"span_us": (hi - lo) / 1e3, "busy_us": busy / 1e3, "idle_us": (hi - lo - busy) / 1e3,
            "overlap_us": (sum(e.dur for e in kers) - busy) / 1e3, "nkern": len(kers),
            "gaps": sorted(gaps, key=lambda g: -g["gap_us"])}


def med(vals):
    return statistics.median(vals) if vals else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--reps", type=int, default=5, help="replays per shape when the trace has no markers")
    ap.add_argument("--min-gap", type=float, default=0.5, help="a gap this large (us) counts as a fusion target")
    ap.add_argument("--top", type=int, default=4, help="gap pairs per shape in the table")
    ap.add_argument("--json", default="", help="write the full per-shape analysis here")
    args = ap.parse_args()

    path = Path(args.csv)
    evs = load(path)
    man = json.loads(Path(args.manifest).read_text()) if args.manifest and Path(args.manifest).exists() else {}
    shapes = man.get("shapes") or []
    labels = {s["index"]: s["label"] for s in shapes}
    reps = man.get("reps", args.reps)
    nlabels = (max(labels) + 1) if labels else 32
    log(f"[o3parse] {dc_rel(path)}: {len(evs)} kernel rows, markers "
        f"{sum(1 for e in evs if MARK in e.name)}, flush rows {sum(1 for e in evs if FLUSH in e.name)}")

    groups = group(evs, nlabels, reps)
    if not groups:
        log("[o3parse] ERROR: no marker and no flush rows -- is this the cuda_gpu_trace export of an O3 report?")
        return 1

    per_shape: dict[int, list[dict]] = {}
    for idx, ges in groups:
        reps_evs = replays(ges)
        per_shape.setdefault(idx, []).extend(stat(r) for r in reps_evs if r)

    rows, gap_rows, kern_tot = [], [], {}
    all_pairs: dict[tuple, list[float]] = {}
    for idx in sorted(per_shape):
        st = per_shape[idx]
        if not st:
            continue
        span, busy, idle = med([s["span_us"] for s in st]), med([s["busy_us"] for s in st]), med([s["idle_us"] for s in st])
        ov = med([s["overlap_us"] for s in st])
        rows.append([idx, (labels.get(idx, "?") or "?")[:44], len(st), f"{span:.2f}", f"{busy:.2f}",
                     f"{idle:.2f}", f"{100 * idle / span:.0f}%" if span else "-",
                     f"{ov:.2f}", f"{100 * ov / max(busy, 1e-9):.0f}%",
                     med([s["nkern"] for s in st])])
        pairs: dict[tuple, list[float]] = {}
        for s in st:
            for g in s["gaps"]:
                pairs.setdefault((g["prev"], g["next"]), []).append(g["gap_us"])
        for (p, n), vals in sorted(pairs.items(), key=lambda kv: -med(kv[1]))[: args.top]:
            if med(vals) < args.min_gap * 0.5:
                continue
            gap_rows.append([idx, f"{p} -> {n}"[:52], f"{med(vals):.2f}", f"{100 * med(vals) / span:.0f}%"
                             if span else "-", f"{len(vals)}/{len(st)}"])
        for (p, n), vals in pairs.items():
            all_pairs.setdefault((p, n), []).extend(vals)

    # kernel time share, aggregated over every replay
    for idx, ges in groups:
        for r in replays(ges):
            for e in r:
                k = kind(e.name)
                d = kern_tot.setdefault(k, [0, 0])
                d[0] += 1
                d[1] += e.dur / 1e3

    log("")
    log("Per shape (median of the replays; span = last kernel end - first start, all streams)")
    log(tab(rows, ["i", "shape", "reps", "span us", "busy us", "idle us", "idle", "ovl us", "ovl/busy", "nkern"],
            "llrrrrrrrr"))
    log("")
    if gap_rows:
        log(f"Largest inter-link gaps (median over replays, >= {args.min_gap * 0.5:.1f} us)")
        log(tab(gap_rows, ["i", "prev -> next", "gap us", "of span", "reps"], "llrrr"))
    else:
        log("No inter-link gaps above the reporting floor: every kernel started before the previous one ended.")
    log("")
    log("Kernel time share (all replays, all shapes)")
    tot = sum(v[1] for v in kern_tot.values()) or 1.0
    log(tab([[k[:44], v[0], f"{v[1]:.1f}", f"{100 * v[1] / tot:.0f}%"] for k, v in
             sorted(kern_tot.items(), key=lambda kv: -kv[1][1])],
            ["kernel", "rows", "sum us", "share"], "lrrr"))

    # ---- decision
    cand = sorted(((med(v), k) for k, v in all_pairs.items() if v), reverse=True)
    top = next((c for c in cand if c[0] >= args.min_gap), None)
    idle_share = med([100 * float(r[5]) / float(r[3]) for r in rows if float(r[3]) > 0]) if rows else 0.0
    span_med = med([float(r[3]) for r in rows]) if rows else 0.0
    if top:
        g, (p, n) = top
        share = 100 * g / span_med if span_med else 0.0
        worth = g >= args.min_gap and share >= 1.0
        verdict = (f"{'fuse ' + p + ' -> ' + n + ' first' if worth else 'no fusion boundary worth a round'}: "
                   f"largest median inter-link gap {g:.2f} us = {share:.1f}% of a {span_med:.0f} us replay "
                   f"(median idle {idle_share:.0f}% of span)"
                   + ("" if worth else " -> the chain is not launch/fusion-bound; next round = bandwidth (O3b)"))
    else:
        mx = cand[0] if cand else (0.0, ("-", "-"))
        verdict = (f"no inter-link gap >= {args.min_gap:.1f} us (largest {mx[0]:.2f} us "
                   f"{mx[1][0]} -> {mx[1][1]}; median idle {idle_share:.0f}% of span) -> the chain is not "
                   "launch/fusion-bound; next round = bandwidth (O3b)")
    if args.json:
        Path(args.json).write_text(json.dumps({"per_shape": {str(k): v for k, v in per_shape.items()},
                                               "labels": labels, "pairs": {f"{k[0]} -> {k[1]}": med(v)
                                                                           for k, v in all_pairs.items()},
                                               "decision": verdict}, indent=1))
    log("")
    log(f"DECISION O3: {verdict}")
    return 0


def dc_rel(p):
    try:
        return str(Path(p).resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(p)


def tab(rows, headers, aligns=""):
    txt = [[("" if v is None else str(v)) for v in r] for r in rows]
    w = [max([len(headers[i])] + [len(r[i]) for r in txt]) for i in range(len(headers))]
    a = [(aligns[i] if i < len(aligns) else "l") for i in range(len(headers))]
    f = lambda r: "  ".join((c.rjust(w[i]) if a[i] == "r" else c.ljust(w[i])) for i, c in enumerate(r))  # noqa: E731
    return "\n".join([f(headers), f(["-" * x for x in w])] + [f(r) for r in txt])


if __name__ == "__main__":
    sys.exit(main())
