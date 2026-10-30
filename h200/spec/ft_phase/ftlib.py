#!/usr/bin/env python3
"""Shared helpers of the FT-2 / ft_phase passes (pure Python, no GPU; unit-tested by test_ftlib.py).

  * CSV schema: the FT-2 per-item table. First eight columns are the contract with the FT-1 table
    (shape, item, kind, clean_us, nsys_us, floor_sol_us, excess_us, source); extras follow.
  * floors: the judge's own formula (reference.speed_of_light_ns at 4.8 TB/s / 989 TFLOP/s), never ncu dram bytes.
    Prefill adds a COMPONENT split of the same formula (attention / experts / dense_gemm / glue).
  * nsys: cuda_gpu_trace CSV -> replays (cut by the driver's three spin markers) -> per-kernel dur / exclusive time
    and gap rows.
  * nvidia-smi 100 ms log -> busy-only clocks + SW power cap fraction.
Reading rules are pre-registered in the READMEs; everything here only computes.
"""
from __future__ import annotations

import csv
import io
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

HW = {"hbm_bytes_per_s": 4.8e12, "bf16_dense_flops_per_s": 989e12}   # the judge's (reference.speed_of_light_ns hw)

# FT-1's column set (h200/spec/ft1/ft1_report.py COLS), so FT-1 and FT-2 tables concatenate; FT-2 fills what it measures and
# writes "not measured" in the rest (SGLang, why / falsifier / mechanism are FT-1 / KernelLab work, not this pass).
CSV_COLS = ["problem", "file", "shape", "idx", "item", "role", "kind", "clean_us", "nsys_us", "nsys_ruleB_us", "floor_sol_us",
            "floor_actual_us", "excess_us", "excess_basis", "sglang_us", "score_pct_per_us", "pct_if_removed", "time_shift_us",
            "why_hypothesis", "falsifier_test", "mechanism", "evidence"]
SPIN_RX = re.compile(r"spin_kernel")                       # torch.cuda._sleep(): the driver's replay markers
FLUSH_HINTS = ("reduce_kernel", "reduce_1Block", "cub::", "DeviceReduce")   # torch.sum flush kernels (informational)


def q(v, p):
    """Linear-interpolated percentile of a list (p in 0..100)."""
    s = sorted(v)
    if not s:
        return float("nan")
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * p / 100.0
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return float(s[lo] + (s[hi] - s[lo]) * (k - lo))


def med(v):
    return float(statistics.median(v)) if v else float("nan")


def fnum(v, nd=3):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def write_rows(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in CSV_COLS})


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


# ------------------------------------------------------------------------------------------------ floors
def sol_us(bytes_moved: float, flops: float) -> float:
    return 1e6 * max(bytes_moved / HW["hbm_bytes_per_s"], flops / HW["bf16_dense_flops_per_s"])


def prefill_components(ref, batch: int, ctx: int, layer: str, q_len: int = 1, spread: str = "fixed",
                       router_load: float = 0.0, router_distinct: float = 0.0, **_) -> dict:
    """reference.speed_of_light_ns of the prefill problem, split into its terms: {group: (bytes, flops)}.

    Groups: attention (KV bytes + attention FLOPs), experts (touched expert weights + routed GEMM FLOPs), dense_gemm
    (qkv, o, pooler, unpooler, router: weight bytes + FLOPs), glue (activation bytes, norms / boundaries / gather).
    sum of bytes and flops over the groups == the reference's totals EXACTLY (test_ftlib.py), so the group floors
    (max of each group's bytes- and FLOP-time) add up to >= the judge's floor (max of sums <= sum of maxes).
    """
    tokens = batch * q_len
    unpooled = ref.UNPOOL_SLICE if tokens <= 8 else ref.HIDDEN
    dense = ref.QKV_SIZE * ref.HIDDEN + ref.HIDDEN * ref.Q_SIZE + ref.D_EXPERT * ref.HIDDEN + unpooled * ref.D_EXPERT
    touched = max(1 if tokens < 16 else 2 if tokens < 128 else 6, ref.ROUTING_SHARE * router_distinct)
    local_routes = max(tokens, ref.ROUTING_SHARE * router_load)
    per_expert = 3 * ref.D_EXPERT * ref.D_EXPERT
    attended = min(ctx, ref.SLIDING_WINDOW) if layer == "sliding" else ctx
    kv_tokens = batch * attended * ref._shortest_share(spread)
    return {
        "attention": (kv_tokens * ref.KV_SIZE * 2, 4.0 * kv_tokens * q_len * ref.Q_SIZE),
        "experts": (touched * per_expert * (0.5 + 1 / ref.BLOCK), 2.0 * local_routes * per_expert),
        "dense_gemm": (2 * dense + 4 * ref.N_EXPERTS * ref.HIDDEN, 2.0 * tokens * (dense + ref.N_EXPERTS * ref.HIDDEN)),
        "glue": (tokens * ref.HIDDEN * (4 + 2) * 2, 0.0),
    }


def component_floors_us(comp: dict) -> dict:
    return {g: sol_us(b, f) for g, (b, f) in comp.items()}


def prefill_group(kernel_name: str) -> str:
    """Kernel -> floor group by name (documented heuristic; nvjet/cublas = the dense GEMMs)."""
    n = kernel_name
    if "attn_" in n or "qk_prep" in n or "flash" in n.lower() or "fmha" in n.lower():
        return "attention"
    if "moe_fused" in n:
        return "experts"
    if n.startswith("nvjet") or "cublas" in n.lower() or "gemm" in n.lower() or "splitK" in n:
        return "dense_gemm"
    return "glue"


# ------------------------------------------------------------------------------------------------ nsys
def read_nsys_trace(path: Path) -> list[dict]:
    """nsys `stats --report cuda_gpu_trace --format csv` -> [{start, dur, end, name, stream, device, ...}] sorted by start.

    Tolerant of the banner lines nsys prints before the header and of the column spelling between versions.
    """
    text = Path(path).read_text(errors="replace")
    lines = text.splitlines()
    h = next((i for i, ln in enumerate(lines) if ln.startswith('"Start') or ln.startswith("Start")), None)
    if h is None:
        return []
    rd = csv.DictReader(io.StringIO("\n".join(lines[h:])))
    out = []
    for r in rd:
        try:
            st = float(r.get("Start (ns)") or r.get("Start"))
            du = float(r.get("Duration (ns)") or r.get("Duration"))
        except (TypeError, ValueError):
            continue
        name = r.get("Name") or r.get("Kernel Name") or ""
        out.append({"start": st, "dur": du, "end": st + du, "name": name,
                    "stream": r.get("Strm") or r.get("Stream") or "", "device": r.get("Device") or "",
                    "grid": "x".join(str(r.get(k, "")) for k in ("GrdX", "GrdY", "GrdZ")),
                    "block": "x".join(str(r.get(k, "")) for k in ("BlkX", "BlkY", "BlkZ")),
                    "node": r.get("GraphNodeId") or r.get("Graph Node ID") or ""})
    out.sort(key=lambda e: e["start"])
    return out


SEP_SPINS = 6      # ftdrv.FtTimer.separator(): back-to-back spin kernels between two shapes


def split_segments(events: list[dict], sep: int = SEP_SPINS) -> list[list[dict]]:
    """Cut the trace at the driver's shape separators: a run of >= `sep` adjacent spin kernels whose LAST `sep` are the separator
    (the spins before them are the previous replay's end marker and stay with that segment). Returns the event lists BEFORE
    each separator, one per shape in order; stray kernels after the last separator are dropped."""
    segs, cur = [], []
    i, n = 0, len(events)
    while i < n:
        if SPIN_RX.search(events[i]["name"]):
            j = i
            while j < n and SPIN_RX.search(events[j]["name"]):
                j += 1
            if j - i >= sep:
                cur.extend(events[i:j - sep])
                segs.append(cur)
                cur = []
            else:
                cur.extend(events[i:j])
            i = j
        else:
            cur.append(events[i])
            i += 1
    return segs


def cut_replays(events: list[dict]) -> list[dict]:
    """Cut the trace into replays with the driver's markers: per timed iteration three spin kernels
    (gate, start marker, end marker). Replay kernels = everything that starts between the start and end marker.
    Returns [{kernels: [...], t_head: marker-end -> first kernel start (ns)}]. Warmup / capture kernels outside the
    marker pairs are dropped on purpose. The markers' count must be a multiple of 3 (checked by the caller)."""
    spins = [i for i, e in enumerate(events) if SPIN_RX.search(e["name"])]
    reps = []
    for j in range(0, len(spins) - 2, 3):
        a, b = spins[j + 1], spins[j + 2]          # start marker, end marker
        ks = [e for e in events[a + 1:b] if not SPIN_RX.search(e["name"])]
        if not ks:
            continue
        reps.append({"kernels": ks, "t_head": ks[0]["start"] - events[a]["end"]})
    return reps


def analyse_replay(ks: list[dict]) -> dict:
    """Per replay: span, per-kernel own duration and EXCLUSIVE time, gap intervals.

    Exclusive rule A (documented, = FT-1's rule A): every instant of [first start, last end] is owned by the EARLIEST-started kernel still
    running; instants where nothing runs are gaps. A PDL-overlapped kernel therefore owns only the time after its
    predecessor ended (its wait inside the overlap belongs to the predecessor's window); excl sums + gaps = span.
    Gap rows are keyed by (kernel before, kernel after)."""
    ks = sorted(ks, key=lambda e: (e["start"], e["end"]))
    t0 = ks[0]["start"]
    n = len(ks)
    excl = [0.0] * n
    excl_b = [0.0] * n
    gaps = []                                       # (before_idx, after_idx, ns)
    # sweep over the union of intervals, owner = earliest-started kernel active at each instant
    pts = sorted({e["start"] for e in ks} | {e["end"] for e in ks})
    last_end_idx = 0
    for a, b in zip(pts, pts[1:]):
        act = [i for i, e in enumerate(ks) if e["start"] <= a and e["end"] >= b]
        if act:
            excl[min(act)] += b - a
            excl_b[max(act)] += b - a            # rule B: the LATEST-started active kernel (overlap credited to the successor)
            last_end_idx = max(act, key=lambda i: ks[i]["end"])
        else:
            nxt = min(i for i, e in enumerate(ks) if e["start"] >= b)
            prev = max((i for i, e in enumerate(ks) if e["end"] <= a), key=lambda i: ks[i]["end"])
            gaps.append((prev, nxt, b - a))
    span = max(e["end"] for e in ks) - t0
    return {"span_ns": span, "dur_ns": [e["dur"] for e in ks], "excl_ns": excl, "exclb_ns": excl_b, "gaps": gaps,
            "overlap_ns": [e["dur"] - x for e, x in zip(ks, excl)], "names": [e["name"] for e in ks],
            "starts_ns": [e["start"] - t0 for e in ks]}


def summarize_replays(reps: list[dict], drop: int = 0) -> dict:
    """Median over replays (first `drop` ones removed as warmup). Kernel identity = ordinal + name; replays whose
    kernel list differs from the modal one are counted in `n_odd` and left out of the per-kernel medians."""
    an = [analyse_replay(r["kernels"]) for r in reps[drop:]]
    if not an:
        return {}
    sigs = [tuple(a["names"]) for a in an]
    modal = max(set(sigs), key=sigs.count)
    good = [a for a, s in zip(an, sigs) if s == modal]
    nk = len(modal)
    kern = []
    for i in range(nk):
        kern.append({"name": modal[i], "dur_us": med([a["dur_ns"][i] for a in good]) / 1e3,
                     "dur_p10": q([a["dur_ns"][i] for a in good], 10) / 1e3,
                     "dur_p90": q([a["dur_ns"][i] for a in good], 90) / 1e3,
                     "excl_us": med([a["excl_ns"][i] for a in good]) / 1e3,
                     "exclb_us": med([a["exclb_ns"][i] for a in good]) / 1e3,
                     "overlap_us": med([a["overlap_ns"][i] for a in good]) / 1e3,
                     "start_us": med([a["starts_ns"][i] for a in good]) / 1e3})
    gd = defaultdict(list)
    for a in good:
        per = defaultdict(float)
        for p, nx, ns in a["gaps"]:
            per[(p, nx)] += ns
        for k, v in per.items():
            gd[k].append(v)
    gaps = []
    for (p, nx), v in sorted(gd.items()):
        # a gap present in only some replays still counts as zero in the others
        vv = v + [0.0] * (len(good) - len(v))
        gaps.append({"before": p, "after": nx, "us": med(vv) / 1e3, "n_present": len(v)})
    return {"n": len(good), "n_odd": len(an) - len(good), "span_us": med([a["span_ns"] for a in good]) / 1e3,
            "span_p10": q([a["span_ns"] for a in good], 10) / 1e3, "span_p90": q([a["span_ns"] for a in good], 90) / 1e3,
            "head_us": med([r["t_head"] for r in reps[drop:]]) / 1e3, "kernels": kern, "gaps": gaps}


# ------------------------------------------------------------------------------------------------ nvidia-smi
def smi_summary(path: Path, busy_util: int = 50, cap_bits=(0x4,)) -> dict:
    """nvidia-smi `--query-gpu=timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,utilization.gpu[,power.draw]
    --format=csv,noheader -lms 100` log -> busy-only clock stats.

    busy = utilization.gpu >= busy_util (%); sw_power_cap_frac = share of busy samples with the SW power cap bit
    (0x4) set; any_slow_frac = share with any of SwPowerCap / HwSlowdown / SwThermal / HwThermal / PowerBrake
    (mask 0xEC). Non-numeric rows are skipped."""
    rows = []
    for ln in Path(path).read_text(errors="replace").splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) < 5:
            continue
        try:
            sm = float(p[1].split()[0])
            mem = float(p[2].split()[0])
            ev = int(p[3], 16) if p[3].lower().startswith("0x") else int(float(p[3]))
            ut = float(p[4].split()[0])
        except (ValueError, IndexError):
            continue
        pw = None
        if len(p) > 5:
            try:
                pw = float(p[5].split()[0])
            except (ValueError, IndexError):
                pw = None
        rows.append((sm, mem, ev, ut, pw))
    busy = [r for r in rows if r[3] >= busy_util]
    out = {"n_all": len(rows), "n_busy": len(busy)}
    if busy:
        sms = [r[0] for r in busy]
        out.update({"sm_mhz_p10": q(sms, 10), "sm_mhz_med": med(sms), "sm_mhz_p90": q(sms, 90),
                    "sm_mhz_min": min(sms), "mem_mhz_med": med([r[1] for r in busy]),
                    "sw_power_cap_frac": sum(1 for r in busy if r[2] & 0x4) / len(busy),
                    "any_slow_frac": sum(1 for r in busy if r[2] & 0xEC) / len(busy)})
        pws = [r[4] for r in busy if r[4] is not None]
        if pws:
            out["power_w_med"] = med(pws)
    return out
