#!/usr/bin/env python3
"""XP3 v4 nsys evidence: the F2 repair of the XP3 v2 profile check (xp3_v2_review_sol.md). CPU only.

  python3 xp3v4_nsys_report.py RESULTS_DIR     needs nsys_cuda_gpu_trace.csv, nsys_schedule.json, nsys_receipt.json, hw_receipt.csv
                                               writes (on PASS) nsys_summary.json, nsys_ops.csv, nsys_report.md, nsys_lanes.svg
                                               exit 0 PASS, 3 FAIL (a FAIL makes the whole experiment evidence INVALID)

What v2 accepted and v3 refuses (each case mutation-tested through the actual CLI against the v2 checker, which passed it):
 * ANY kernel whose name contains `reduce_kernel` as the flush. v3 allow-lists exactly ONE function: the float32 sum
   `at::native::reduce_kernel<512, 1, ReduceOp<float, func_wrapper_t<float, sum_functor<float,float,float>::operator()(TensorIterator&)::
   [lambda(float,float) (instance 1)]>, unsigned int, float, 4, 4>`, spelled by nsys with `(int)` casts (bare numbers also accepted).
 * dropped launch axes. v3 keeps GrdX/Y/Z and BlkX/Y/Z of every op: the reader must be (grid,1,1) x (512,1,1); the flush reduction must be
   exactly the configuration derived from torch's own source for a contiguous 67,108,864-float one-output sum on this GPU
   (`reduce_config_1d`: block (512,1,1), grid (1,528,1) for 132 SMs, SOURCE: torch 2.14.1 ATen/native/cuda/Reduce.cuh lines 1040-1185); the
   memset must have EVERY launch field empty and carry exactly the semaphore size that configuration needs (4 bytes), checked from the
   CSV's Bytes (MB) column AND from Throughput x Duration (the Bytes column alone is rounded to 0.000).
 * blank or foreign lane identity. Device, context and stream are required, parseable and constant; the device name must be the H200 of the
   run's hardware receipt (single visible GPU) and the reader/flush stream must be that one stream.
Duration is retained only as a NECESSARY sanity gate ((256 MiB - 64 MiB L2 bound)/4.8 TB/s); it never proves which bytes were touched.
Unknown first-CUDA behaviour (another reduction config, another name, a second reduction kernel, a different memset size) FAILS the profile;
the predeclared contract is not widened after data. The flush signature is exactly (memset, reduce).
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
V2 = HERE.parent / "xp3_v2"
sys.path.insert(0, str(V2))
import xp3v2_nsys_report as r2  # noqa: E402  (pinned, reused: write_outputs / lanes_svg / READER regex pieces)
import xp3v2_spec as S  # noqa: E402

_I = r"\s*(?:\(int\))?\s*(\d+)"
READER_RE = r2.READER_RE
# fetched real H200 row (h200/results/ft2/bf16/n_cuda_gpu_trace.csv:41), whitespace/cast-insensitive:
REDUCE_RE = re.compile(
    r"^void at::native::reduce_kernel<" + _I + "," + _I + r",\s*at::native::ReduceOp<float,\s*at::native::func_wrapper_t<float,\s*"
    r"at::native::sum_functor<float,\s*float,\s*float>::operator\s*\(\)\(at::TensorIterator\s*&\)::\[lambda\(float,\s*float\) \(instance 1\)\]>,\s*"
    r"unsigned int,\s*float," + _I + "," + _I + r"\s*>\s*>\(T3\)$")
FLUSH_SIGNATURE = ("memset", "flush_reduce")
OVERLAP_TOL_NS = 100.0
FLUSH_MIN_US = (S.FLUSH_BYTES - S.L2_UPPER_BYTES) / S.FLOOR_BPS * 1e6
AXES = ("GrdX", "GrdY", "GrdZ", "BlkX", "BlkY", "BlkZ")
MAX_THREADS_PER_SM = 2048          # sm_90
DEVICE_RE = re.compile(r"^NVIDIA H200 \((\d+)\)$")


def div_up(a, b):
    return (a + b - 1) // b


def last_pow2(n):
    return 1 << (n.bit_length() - 1)


def reduce_config_1d(numel: int, sms: int, max_threads_per_sm: int = MAX_THREADS_PER_SM) -> dict:
    """SOURCE-derived replica of torch's setReduceConfig + launch for ONE case: a contiguous 1-D float32 tensor reduced over dim 0 to one
    output (torch 2.14.1 ATen/native/cuda/Reduce.cuh:1040-1185 setReduceConfig, :74-215 ReduceConfig, :1257-1266 semaphore memset).
    Not a general reimplementation: every branch below is the one this case takes; any other torch behaviour fails the profile."""
    vt0 = input_vec = 4
    num_outputs, inputs = 1, numel
    dim0, dim1 = inputs // input_vec, 1                        # reduction on the fastest dim, dim0 >= 128, 1 reduce dim -> vectorize_input
    max_num_threads = 512                                      # mnt_wrapper<float>, output_vec_size 1
    dim0_pow2 = last_pow2(dim0) if dim0 < max_num_threads else max_num_threads
    dim1_pow2 = last_pow2(dim1) if dim1 < max_num_threads else max_num_threads
    bw = min(dim0_pow2, 32)
    bh = min(dim1_pow2, max_num_threads // bw)
    bw = min(dim0_pow2, max_num_threads // bh)
    threads = bw * bh
    step_input = bw                                            # input_mult[0] = split_input(block_width)
    values = div_up(inputs, step_input)
    warp_split_threshold = min(bh * 16, 256)
    if values >= warp_split_threshold:
        input_mult1 = step_input                               # split_input(block_height) (x1)
        step_input *= bh
    else:
        input_mult1 = 0
    target_grid = sms * (max_threads_per_sm // threads)
    grid_x, ctas = div_up(num_outputs, 1), 1
    if input_mult1 != 0 and values >= 256 and grid_x <= target_grid:
        c1, c2, c3 = div_up(target_grid, grid_x), div_up(values, 16), div_up(values, 256)
        ctas = min(max(c1, c3), c2)                            # std::clamp(c1, lo=c3, hi=c2)
    should_global_reduce = ctas > 1
    return {"block": (bw, bh, 1), "grid": (grid_x, ctas, 1), "semaphore_bytes": 4 * grid_x if should_global_reduce else 0,
            "global_reduce": should_global_reduce}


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
            row = {"seq": k, "start": float(r["Start (ns)"]), "dur": float(r["Duration (ns)"]), "name": r["Name"],
                   "stream": (r.get("Strm") or "").strip(), "device": (r.get("Device") or "").strip(), "ctx": (r.get("Ctx") or "").strip(),
                   "bytes_mb": (r.get("Bytes (MB)") or "").strip(), "throughput": (r.get("Throughput (MB/s)") or "").strip(),
                   "other_launch": [(r.get(c) or "").strip() for c in ("Reg/Trd", "StcSMem (MB)", "DymSMem (MB)")]}
            for a in AXES:
                row[a] = (r.get(a) or "").strip()
        except (KeyError, ValueError, TypeError):
            raise ValueError(f"unparsable trace row {k}: {r}")
        rows.append(row)
    rows.sort(key=lambda r: (r["start"], r["seq"]))
    return rows


def classify(name: str):
    m = READER_RE.search(name)
    if m:
        u, n, mix, tag = (int(x) for x in m.groups() if x is not None)
        return ("reader", u) if (n, mix, tag) == (0, 0, 0) else ("reader_other", None)
    if name.strip() == "[CUDA memset]":
        return "memset", None
    reduction = REDUCE_RE.match(re.sub(r"\s+", " ", name.strip()))
    if reduction and tuple(map(int, reduction.groups())) == (512, 1, 4, 4):
        return "flush_reduce", None
    return "other", None


def _int_axes(r):
    try:
        return tuple(int(r[a]) for a in AXES)
    except ValueError:
        return None


def evaluate(res: Path) -> dict:
    """strict summary; summary['status'] is PASS only if every check holds"""
    res = Path(res)
    fails: list = []
    out: dict = {"status": "FAIL", "failures": fails}
    try:
        sched_doc = json.loads((res / "nsys_schedule.json").read_text())
        sched = sched_doc["events"]
        tr = read_trace(res / "nsys_cuda_gpu_trace.csv")
        hw = (res / "hw_receipt.csv").read_text()
        receipt = json.loads((res / "nsys_receipt.json").read_text())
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
    # --- hardware binding
    gpu_rows = [l for l in hw.splitlines()[1:] if l.strip()]
    sms = receipt.get("device", {}).get("sms")
    if len(gpu_rows) != 1 or "NVIDIA H200" not in gpu_rows[0]:
        fails.append(f"hardware receipt must list exactly one H200, got {len(gpu_rows)} row(s)")
    if sms != S.SMS_EXPECTED or receipt.get("device", {}).get("cc") != [9, 0]:
        fails.append(f"profile process device {receipt.get('device')} is not the 132-SM sm_90 H200")
        return out
    cfg = reduce_config_1d(S.FLUSH_BYTES // 4, sms)
    out["expected_flush_config"] = {"block": cfg["block"], "grid": cfg["grid"], "semaphore_bytes": cfg["semaphore_bytes"]}
    if not cfg["global_reduce"] or cfg["semaphore_bytes"] != 4:
        fails.append(f"source-derived flush configuration unexpected: {cfg}")
        return out
    # --- lane identity
    for key, label in (("device", "device"), ("ctx", "context"), ("stream", "stream")):
        vals = sorted({r[key] for r in tr})
        if "" in vals or len(vals) != 1:
            fails.append(f"{label} must be present and one value for every captured operation, found {vals}")
    out["streams"] = sorted({r["stream"] for r in tr})
    for r in tr:
        if not (r["ctx"].isdigit() and r["stream"].isdigit()):
            fails.append(f"row {r['seq']}: context/stream not parseable ({r['ctx']!r}, {r['stream']!r})")
            break
    devs = sorted({r["device"] for r in tr})
    if any(not DEVICE_RE.match(d) for d in devs):
        fails.append(f"trace device(s) {devs} are not the H200 of the hardware receipt")
    # --- classify, per-row identity
    bad = []
    for r in tr:
        r["cls"], r["U"] = classify(r["name"])
        if not (math.isfinite(r["dur"]) and r["dur"] > 0 and math.isfinite(r["start"])):
            fails.append(f"non-finite or non-positive duration at trace row {r['seq']}")
        if r["cls"] in ("other", "reader_other"):
            bad.append(r["name"][:90])
    if bad:
        fails.append(f"{len(bad)} unrecognized operation(s) in the capture (only the pinned reader, the torch float-sum reduction and its "
                     f"semaphore memset are allowed), e.g. {sorted(set(bad))[:3]}")
    sem = cfg["semaphore_bytes"]
    for r in tr:
        if r["cls"] == "memset":
            try:
                derived = float(r["throughput"]) * r["dur"] * 1e-3          # MB/s x ns -> bytes
            except ValueError:
                derived = math.nan
            ok = (all(r[a] == "" for a in AXES) and all(x == "" for x in r["other_launch"])
                  and r["bytes_mb"] == "0.000" and math.isfinite(derived) and abs(derived - sem) <= 0.02 * sem)
            if not ok:
                fails.append(f"flush memory op at row {r['seq']} is not the {sem}-byte semaphore memset with every launch field empty "
                             f"(axes {[r[a] for a in AXES]}, Bytes {r['bytes_mb']!r}, derived bytes {derived})")
                break
        elif r["cls"] == "flush_reduce":
            if _int_axes(r) != (cfg["grid"] + cfg["block"]):
                fails.append(f"flush reduction at row {r['seq']} launch {[r[a] for a in AXES]} != source-derived grid {cfg['grid']} block {cfg['block']}")
                break
        elif r["cls"] == "reader":
            g = arms[r["U"]]["grid"] if r["U"] in arms else None
            if _int_axes(r) != (g, 1, 1, S.READER_BLOCK, 1, 1):
                fails.append(f"reader at row {r['seq']} launch {[r[a] for a in AXES]} != (grid {g},1,1) x ({S.READER_BLOCK},1,1)")
                break
    # --- sequence -> units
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
    if sigs != {FLUSH_SIGNATURE}:
        fails.append(f"flush signature(s) {sorted(sigs)} != the one predeclared signature {FLUSH_SIGNATURE}")
    ops, stats = [], {}
    prev_end = None
    for i, (u, ev) in enumerate(zip(units, sched)):
        rd = u["reader"]
        if rd["U"] != ev["U"]:
            fails.append(f"unit {i}: reader U{rd['U']} != scheduled U{ev['U']}")
        red = [f for f in u["flush"] if f["cls"] == "flush_reduce"]
        if sum(f["dur"] for f in red) / 1e3 < FLUSH_MIN_US:
            fails.append(f"unit {i}: flush reduction {sum(f['dur'] for f in red) / 1e3:.2f} us < {FLUSH_MIN_US:.2f} us (necessary bound; cannot have read {S.FLUSH_BYTES} bytes)")
        seq = u["flush"] + [rd]
        for a, b in zip(seq, seq[1:]):
            if b["start"] < a["start"] + a["dur"] - OVERLAP_TOL_NS:
                fails.append(f"unit {i}: operations overlap on one stream ({a['cls']} -> {b['cls']})")
        if prev_end is not None and seq[0]["start"] < prev_end - OVERLAP_TOL_NS:
            fails.append(f"unit {i}: starts before the previous unit ended")
        prev_end = rd["start"] + rd["dur"]
        for o in seq:
            ops.append({"unit": i, "cell": ev["cell"], "U": ev["U"], "kind": ev["kind"], "rep": ev["rep"], "op": o["cls"], "stream": o["stream"],
                        "start_ns": o["start"], "dur_us": o["dur"] / 1e3, "grid": o["GrdX"], "block": o["BlkX"], "_o": o})
        c = stats.setdefault((ev["cell"], ev["U"], ev["kind"]), {"reader": [], "flush": [], "memset": [], "w_flush_reader": [],
                                                                  "w_reader_next": [], "bytes": ev["bytes"]})
        c["reader"].append(rd["dur"] / 1e3)
        c["flush"].append(sum(f["dur"] for f in red) / 1e3)
        c["memset"].append(sum(f["dur"] for f in u["flush"] if f["cls"] == "memset") / 1e3)
        c["w_flush_reader"].append((rd["start"] - (u["flush"][-1]["start"] + u["flush"][-1]["dur"])) / 1e3 if u["flush"] else None)
        nxt = units[i + 1]["flush"][0] if i + 1 < len(units) and units[i + 1]["flush"] else None
        c["w_reader_next"].append((nxt["start"] - (rd["start"] + rd["dur"])) / 1e3 if nxt else None)
    flat = [o["_o"] for o in ops]
    for k, o in enumerate(ops):
        p, n = (flat[k - 1] if k else None), (flat[k + 1] if k + 1 < len(flat) else None)
        o["wait_before_us"] = (flat[k]["start"] - (p["start"] + p["dur"])) / 1e3 if p else None
        o["wait_after_us"] = (n["start"] - (flat[k]["start"] + flat[k]["dur"])) / 1e3 if n else None
        del o["_o"]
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


def write_outputs(res: Path, summary: dict):
    r2.write_outputs(res, summary)       # same tables / csv / svg; v2 writer is pinned and unchanged


def main():
    res = Path(sys.argv[1])
    s = evaluate(res)
    write_outputs(res, s)
    print(f"XP3V4 NSYS REPORT {s['status']} units={s.get('n_units')} " + "; ".join(s["failures"][:3]), flush=True)
    sys.exit(0 if s["status"] == "PASS" else 3)


if __name__ == "__main__":
    main()
