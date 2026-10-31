#!/usr/bin/env python3
"""XP3 v2 nsys evidence: strict check of the profiled pass + per-operation table + lane diagram. CPU only.

  python3 xp3v2_nsys_report.py RESULTS_DIR     needs nsys_cuda_gpu_trace.csv (nsys stats --report cuda_gpu_trace) + nsys_schedule.json
                                               writes nsys_summary.json, nsys_ops.csv, nsys_report.md, nsys_lanes.svg
                                               exit 0 PASS, 3 FAIL (a FAIL makes the whole experiment evidence INVALID: no partial credit)

The profile is evidence about WHERE time goes; it is never the timing estimator (clean, unprofiled graph timing is). What is checked:
 * the schedule file equals the schedule regenerated from xp3v2_spec (18 cells x 2 arms x NSYS_REPS replays, exact order);
 * every GPU operation in the capture is accounted for: only [flush ops..., reader] units, nothing else, one stream for all of them;
 * every unit's reader is the expected U{4,8} N0 MIX0 TAG0 kernel with the recorded grid and 512 threads;
 * every unit has the SAME flush signature, drawn from {(reduce), (memset, reduce), (memset, reduce, reduce)} (the memset must be a small
   launch-less memory op), and the reduce kernel(s) lasted at least
   (FLUSH - 64 MiB L2 upper bound) / 4.8 TB/s: a flush that cannot have read the 256 MiB buffer is not a cold-L2 flush;
 * all durations finite and positive; same-stream operations never overlap (within 100 ns of timestamp rounding).
"""
from __future__ import annotations

import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xp3v2_spec as S  # noqa: E402

# nsys prints DEMANGLED names with explicit casts, e.g. `void xp1::alu_stream<(int)4, (int)0, (int)0, (int)0>(...)` (same style as the
# sk2_kernel<(int)1, ...> rows of the real traces in h200/results); the mangled form is accepted too.
_I = r"\s*(?:\(int\))?\s*(\d+)"
READER_RE = re.compile(r"alu_stream(?:ILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E|<" + _I + "," + _I + "," + _I + "," + _I + r"\s*>)")
ALLOWED_FLUSH_SIGS = {("flush_reduce",), ("memset", "flush_reduce"), ("memset", "flush_reduce", "flush_reduce")}   # predeclared; real torch 2.14 H200 rows: memset then ONE reduce_kernel
OVERLAP_TOL_NS = 100.0
MEMSET_MAX_MB = 0.004          # the torch reduction-semaphore memset is a few tens of bytes (source-derived 32 B for a 2-D case); 4 KiB bound
FLUSH_MIN_US = (S.FLUSH_BYTES - S.L2_UPPER_BYTES) / S.FLOOR_BPS * 1e6


def read_trace(path: Path) -> list:
    text = Path(path).read_text(errors="replace")
    i = text.find('"Start (ns)"')
    if i < 0:
        i = text.find("Start (ns)")
    if i < 0:
        raise ValueError("no 'Start (ns)' header in the trace")
    rows = []
    for k, r in enumerate(csv.DictReader(text[i:].splitlines())):
        try:
            rows.append({"seq": k, "start": float(r["Start (ns)"]), "dur": float(r["Duration (ns)"]), "name": r.get("Name", ""),
                         "stream": r.get("Strm", ""), "grid": r.get("GrdX", ""), "block": r.get("BlkX", ""),
                         "device": r.get("Device", ""), "ctx": r.get("Ctx", ""), "bytes_mb": r.get("Bytes (MB)", "")})
        except (KeyError, ValueError, TypeError):
            raise ValueError(f"unparsable trace row {k}: {r}")
    rows.sort(key=lambda r: (r["start"], r["seq"]))
    return rows


def classify(name: str):
    m = READER_RE.search(name)
    if m:
        u, n, mix, tag = (int(x) for x in m.groups() if x is not None)
        return ("reader", u) if (n, mix, tag) == (0, 0, 0) else ("reader_other", None)
    if name.strip() == "[CUDA memset]":
        return "memset", None
    if "reduce_kernel" in name:
        return "flush_reduce", None
    return "other", None


def evaluate(res: Path) -> dict:
    """returns the strict summary; summary['status'] is PASS only if every check holds"""
    res = Path(res)
    fails: list = []
    out: dict = {"status": "FAIL", "failures": fails}
    try:
        sched_doc = json.loads((res / "nsys_schedule.json").read_text())
        sched = sched_doc["events"]
        tr = read_trace(res / "nsys_cuda_gpu_trace.csv")
    except Exception as e:  # noqa: BLE001
        fails.append(f"inputs unreadable: {type(e).__name__}: {e}")
        return out
    exp = S.expected_schedule(S.NSYS_REPS)
    if [{k: e.get(k) for k in exp[0]} for e in sched] != exp:
        fails.append(f"nsys_schedule.json differs from the pre-registered schedule ({len(sched)} events vs {len(exp)} expected)")
        return out
    arms = {int(k): v for k, v in sched_doc.get("reader_arms", {}).items()}
    if sorted(arms) != S.READERS:
        fails.append("schedule lacks the reader arm table")
        return out
    # --- sequence -> units
    streams = sorted({r["stream"] for r in tr})
    out["streams"] = streams
    if len(streams) != 1:
        fails.append(f"expected exactly 1 stream for all captured operations, found {streams}")
    bad = []
    for r in tr:
        r["cls"], r["U"] = classify(r["name"])
        if not (math.isfinite(r["dur"]) and r["dur"] > 0 and math.isfinite(r["start"])):
            fails.append(f"non-finite or non-positive duration at trace row {r['seq']}")
        if r["cls"] in ("other", "reader_other"):
            bad.append(r["name"][:80])
    if bad:
        fails.append(f"{len(bad)} unrecognized operation(s) in the capture, e.g. {sorted(set(bad))[:4]}")
    if len(set(r["device"] for r in tr)) > 1 or len(set(r["ctx"] for r in tr)) > 1:
        fails.append("trace has more than one device or context")
    for r in tr:
        if r["cls"] == "memset":
            try:
                mb = float(r["bytes_mb"])
            except ValueError:
                mb = math.inf
            if not (0 <= mb <= MEMSET_MAX_MB) or str(r["grid"]).strip():
                fails.append(f"flush memory op at row {r['seq']} is not a small launch-less semaphore memset (bytes_mb={r['bytes_mb']!r})")
                break
    units, cur = [], []
    for r in tr:
        if r["cls"] == "reader":
            units.append({"flush": cur, "reader": r})
            cur = []
        elif r["cls"] in ("memset", "flush_reduce"):
            cur.append(r)
    if cur:
        fails.append(f"{len(cur)} flush-class operation(s) after the last reader")
    if len(units) != len(sched):
        fails.append(f"{len(units)} reader operations in the trace vs {len(sched)} scheduled replays")
        return out
    sigs = {tuple(f["cls"] for f in u["flush"]) for u in units}
    out["flush_signatures"] = sorted(list(s) for s in sigs)
    if len(sigs) != 1 or next(iter(sigs)) not in ALLOWED_FLUSH_SIGS:
        fails.append(f"flush signature(s) {sorted(sigs)} are not one single allowed signature {sorted(ALLOWED_FLUSH_SIGS)}")
    # --- per unit checks + per-op gaps
    ops, stats = [], {}
    prev_end = None
    for i, (u, ev) in enumerate(zip(units, sched)):
        rd = u["reader"]
        if rd["U"] != ev["U"]:
            fails.append(f"unit {i}: reader U{rd['U']} != scheduled U{ev['U']}")
        if str(int(arms[ev["U"]]["grid"])) != str(rd["grid"]).strip() or str(rd["block"]).strip() != str(S.READER_BLOCK):
            fails.append(f"unit {i}: reader launch {rd['grid']}x{rd['block']} != recorded {arms[ev['U']]['grid']}x{S.READER_BLOCK}")
        red = [f for f in u["flush"] if f["cls"] == "flush_reduce"]
        if sum(f["dur"] for f in red) / 1e3 < FLUSH_MIN_US:
            fails.append(f"unit {i}: flush reduce kernel {sum(f['dur'] for f in red) / 1e3:.2f} us < {FLUSH_MIN_US:.2f} us: cannot have read {S.FLUSH_BYTES} bytes")
        seq = u["flush"] + [rd]
        for a, b in zip(seq, seq[1:]):
            if b["start"] < a["start"] + a["dur"] - OVERLAP_TOL_NS:
                fails.append(f"unit {i}: operations overlap on one stream ({a['cls']} -> {b['cls']})")
        if prev_end is not None and seq[0]["start"] < prev_end - OVERLAP_TOL_NS:
            fails.append(f"unit {i}: starts before the previous unit ended")
        prev_end = rd["start"] + rd["dur"]
        for k, o in enumerate(seq):
            ops.append({"unit": i, "cell": ev["cell"], "U": ev["U"], "kind": ev["kind"], "rep": ev["rep"], "op": o["cls"], "stream": o["stream"],
                        "start_ns": o["start"], "dur_us": o["dur"] / 1e3, "grid": o["grid"], "block": o["block"], "_o": o})
        c = stats.setdefault((ev["cell"], ev["U"], ev["kind"]), {"reader": [], "flush": [], "memset": [], "w_flush_reader": [],
                                                                  "w_reader_next": [], "bytes": ev["bytes"]})
        c["reader"].append(rd["dur"] / 1e3)
        c["flush"].append(sum(f["dur"] for f in red) / 1e3)
        c["memset"].append(sum(f["dur"] for f in u["flush"] if f["cls"] == "memset") / 1e3)
        c["w_flush_reader"].append((rd["start"] - (u["flush"][-1]["start"] + u["flush"][-1]["dur"])) / 1e3 if u["flush"] else None)
        nxt = units[i + 1]["flush"][0] if i + 1 < len(units) and units[i + 1]["flush"] else None
        c["w_reader_next"].append((nxt["start"] - (rd["start"] + rd["dur"])) / 1e3 if nxt else None)
    # per-op gap before / after, from the true trace order
    flat = [o["_o"] for o in ops]
    for k, o in enumerate(ops):
        p, n = (flat[k - 1] if k else None), (flat[k + 1] if k + 1 < len(flat) else None)
        o["wait_before_us"] = (flat[k]["start"] - (p["start"] + p["dur"])) / 1e3 if p else None
        o["wait_after_us"] = (n["start"] - (flat[k]["start"] + flat[k]["dur"])) / 1e3 if n else None
        del o["_o"]
    # coverage: every cell x arm exactly NSYS_REPS replays
    summary_cells = {}
    for ds in S.DATASETS:
        for sname, nb in S.SIZES:
            for u in S.READERS:
                for kind in S.NSYS_KINDS:
                    c = stats.get((f"{ds}/{sname}", u, kind))
                    if not c or len(c["reader"]) != S.NSYS_REPS:
                        fails.append(f"cell {ds}/{sname} U{u} {kind}: {0 if not c else len(c['reader'])} replays, expected {S.NSYS_REPS}")
                        continue
                    floor_us = nb / S.FLOOR_BPS * 1e6
                    med = statistics.median(c["reader"])
                    wf = [x for x in c["w_flush_reader"] if x is not None]
                    wn = [x for x in c["w_reader_next"] if x is not None]
                    summary_cells[f"{ds}/{sname}/U{u}/{kind}"] = {
                        "n": len(c["reader"]), "kernel_us_med": med, "kernel_us_min": min(c["reader"]), "kernel_us_max": max(c["reader"]),
                        "flush_us_med": statistics.median(c["flush"]), "memset_us_med": statistics.median(c["memset"]),
                        "wait_flush_to_reader_us_med": statistics.median(wf) if wf else None,
                        "wait_reader_to_next_us_med": statistics.median(wn) if wn else None,
                        "floor_us": floor_us, "x_floor": med / floor_us}
    ratios = {}
    for ds in S.DATASETS:
        for sname, _ in S.SIZES:
            for u in S.READERS:
                a, b = summary_cells.get(f"{ds}/{sname}/U{u}/O1"), summary_cells.get(f"{ds}/{sname}/U{u}/C")
                if a and b:
                    ratios[f"{ds}/{sname}/U{u}"] = b["kernel_us_med"] / a["kernel_us_med"]
    out.update(n_units=len(units), cells=summary_cells, kernel_ratio_C_over_O1=ratios, flush_min_us=FLUSH_MIN_US)
    out["_ops"] = ops
    out["_units"] = units
    out["status"] = "PASS" if not fails else "FAIL"
    return out


def lanes_svg(summary: dict, cell="judge_bf16/pooler_bf16", u=4, n_units=6) -> str:
    """one row per observed stream, boxes sized by measured time, a small arrow for each same-stream wait (no cross-stream waits exist
    unless the checks above failed). Drawn from the first n_units consecutive profiled units of one cell."""
    ops = [o for o in summary["_ops"] if o["cell"] == cell and o["U"] == u]
    if not ops:
        return "<svg xmlns='http://www.w3.org/2000/svg' width='10' height='10'/>"
    first_unit = ops[0]["unit"]
    sel = [o for o in ops if first_unit <= o["unit"] < first_unit + n_units]
    t0 = min(o["start_ns"] for o in sel)
    t1 = max(o["start_ns"] + o["dur_us"] * 1e3 for o in sel)
    W, X0, SC = 1100, 90, (1100 - 110) / max(t1 - t0, 1.0)
    streams = sorted({o["stream"] for o in sel})
    col = {"flush_reduce": "#999999", "memset": "#cccccc", "reader": "#2a6fdb"}
    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{70 + 60 * len(streams)}' font-family='monospace' font-size='10'>",
             f"<text x='6' y='14'>XP3 v2 lane diagram: {cell} U{u}, units {first_unit}..{first_unit + n_units - 1}, "
             f"width = {(t1 - t0) / 1e3:.1f} us (boxes sized by measured duration; reader boxes: blue O1 / orange C)</text>"]
    for si, s in enumerate(streams):
        y = 40 + 60 * si
        parts.append(f"<text x='4' y='{y + 22}'>stream {s}</text><line x1='{X0}' y1='{y + 34}' x2='{W - 10}' y2='{y + 34}' stroke='#ddd'/>")
        prev = None
        for o in [q for q in sel if q["stream"] == s]:
            x, w = X0 + (o["start_ns"] - t0) * SC, max(o["dur_us"] * 1e3 * SC, 1.0)
            c = col[o["op"]] if o["op"] != "reader" else ("#2a6fdb" if o["kind"] == "O1" else "#e8890c")
            parts.append(f"<rect x='{x:.1f}' y='{y}' width='{w:.1f}' height='28' fill='{c}'><title>{o['op']} {o['kind']} unit {o['unit']} "
                         f"{o['dur_us']:.2f} us, wait before {o['wait_before_us']}</title></rect>")
            if o["op"] == "reader":
                parts.append(f"<text x='{x:.1f}' y='{y - 3}'>{o['kind']} {o['dur_us']:.1f}us</text>")
            if prev is not None:
                px = X0 + (prev["start_ns"] - t0 + prev["dur_us"] * 1e3) * SC
                parts.append(f"<line x1='{px:.1f}' y1='{y + 14}' x2='{x:.1f}' y2='{y + 14}' stroke='#333' stroke-width='1' marker-end='url(#a)'/>")
            prev = o
    parts.insert(1, "<defs><marker id='a' markerWidth='6' markerHeight='6' refX='5' refY='3' orient='auto'><path d='M0,0 L6,3 L0,6 z'/></marker></defs>")
    parts.append("</svg>")
    return "\n".join(parts)


def write_outputs(res: Path, summary: dict):
    res = Path(res)
    public = {k: v for k, v in summary.items() if not k.startswith("_")}
    (res / "nsys_summary.json").write_text(json.dumps(public, indent=1, sort_keys=True, allow_nan=False))
    if summary["status"] != "PASS":
        return
    with open(res / "nsys_ops.csv", "w", newline="") as f:
        cols = ["unit", "cell", "U", "kind", "rep", "op", "stream", "start_ns", "dur_us", "wait_before_us", "wait_after_us", "grid", "block"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for o in summary["_ops"]:
            w.writerow({k: o[k] for k in cols})
    (res / "nsys_lanes.svg").write_text(lanes_svg(summary))
    L = ["# XP3 v2 nsys per-operation table (separate PROFILED pass; script-derived from nsys_cuda_gpu_trace.csv)", "",
         f"status **{summary['status']}**; {summary['n_units']} replays; streams {summary['streams']}; flush signature "
         f"{summary['flush_signatures']}; physical flush minimum {summary['flush_min_us']:.1f} us. Medians over {S.NSYS_REPS} replays.", "",
         "Waits are gaps between consecutive GPU operations on the one stream. Reasons are INFERRED, not measured: "
         "flush -> reader = CUDA-graph launch latency after the stream-ordered event record; reader -> next flush = host "
         "`torch.cuda.synchronize()` + Python + the next flush enqueue. Floor = bytes / 4.8 TB/s (uncompressed bytes); a compressible "
         "arm below its floor is INFERRED fewer physical bytes, never a measured ratio.", "",
         "| cell | U | arm | reader us (med [min,max]) | floor us | x floor | flush us | memset us | wait flush->reader us | wait reader->next us |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for key, c in sorted(summary["cells"].items()):
        ds, sz, u, kind = key.split("/")
        f = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
        L.append(f"| {ds}/{sz} | {u[1:]} | {kind} | {c['kernel_us_med']:.2f} [{c['kernel_us_min']:.2f}, {c['kernel_us_max']:.2f}] | "
                 f"{c['floor_us']:.2f} | {c['x_floor']:.2f} | {c['flush_us_med']:.2f} | {c['memset_us_med']:.2f} | "
                 f"{f(c['wait_flush_to_reader_us_med'])} | {f(c['wait_reader_to_next_us_med'])} |")
    L += ["", "## Kernel-only ratio C / O1 (profiled pass; context only, NOT the estimator)", ""]
    L += [f"- {k}: {v:.4f}" for k, v in sorted(summary["kernel_ratio_C_over_O1"].items())]
    (res / "nsys_report.md").write_text("\n".join(L) + "\n")


def main():
    res = Path(sys.argv[1])
    s = evaluate(res)
    write_outputs(res, s)
    print(f"XP3V2 NSYS REPORT {s['status']} units={s.get('n_units')} " + "; ".join(s["failures"][:3]), flush=True)
    sys.exit(0 if s["status"] == "PASS" else 3)


if __name__ == "__main__":
    main()
