# v2.3 root delta: mandatory scalar integer launch geometry/cycles; ambiguous PC samples UNAVAILABLE.
# v2.2 root delta: timing spread and relative clocks are descriptive; raw counter integrity gates stay intact.
#!/usr/bin/env python3
"""KPIP v2 analyzer (KernelLab 2026-10-31). v1 prof_analyze.py (md5 a78ade69) + the fixes of release_review_sol.md
F2/F3/F4/F7/F8; sealed constants copied byte-for-byte from v1 (PREREG.md unchanged; see PREREG_ADDENDUM_V2.md).

  python3 prof_analyze_v2.py OUT_DIR [--json OUT_DIR/verdict.json]
Terminal line (always the last stdout line):  KPIP ANALYZE RAW_COLLECTED  (rc 0)  |  KPIP ANALYZE INVALID <reasons>  (rc 3)
Any exception = INVALID rc 3. Torch-free.
RAW_COLLECTED needs: job_status.json from kpip_supervisor (same run id, no abort, every mandatory arm COLLECTED, recorded
file hashes equal) and every collected arm VALID (identity, schema, units, finite domains, population, reference/post checks,
path gate). v2 emits NO PROMOTE/PARK/UNRESOLVED/MECHANISM_ABSENT/preferred label (F7): profiler durations, r, sep and
dALU are printed as PROFILER DIAGNOSTICS only.
"""
import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
import traceback
from collections import Counter, OrderedDict

# ---------------------------------------------------------------------------------------------------- SEALED CONSTANTS
BASE = "B_rnx4w_kperm3"
VARIANTS = ("B_L6F", "B_L5wF")
CONTEXT = ("A_rnx4w",)
PINS = {"A_rnx4w": "85875d049a47177801566452333872ed", "B_rnx4w_kperm3": "951dbfe720b9b5d8f889a7dbd56e0462",
        "B_L6F": "d61fd4c5ea8d0ce21f03ba153f2cf852", "B_L5wF": "4afe22e8fd326980fbc738819686da43"}
SHAPES = OrderedDict([(3, "T16"), (5, "T32"), (11, "T256")])
PRIMARY = (5, 11)                 # T32, T256 decide; T16 is a no-harm guard
LAUNCHES = 3
PREPARE_LIMIT_S = 300.0
SPREAD_MAX = 0.03                 # within-cell (max/min - 1) of per-call moe_fused duration
CLOCK_TOL = 0.02                  # every moe result's SM clock within +-2% of the job median
MECH_ALU_DROP = 0.02              # ALU-pipe warp instr per call must drop >= 2% vs B at that shape
PROMOTE_R = 0.985                 # duration ratio vs B at T32 or T256
GUARD_R = 1.010                   # no shape worse than +1.0% for PROMOTE
PARK_R = 0.995                    # >= at both T32 and T256 -> PARK
PARK_ANY_R = 1.020                # any shape worse than +2% -> PARK
REQUIRED = ["gpu__time_duration.sum", "sm__cycles_elapsed.avg.per_second", "sm__cycles_elapsed.avg", "smsp__inst_executed.sum",
            "smsp__inst_executed_pipe_alu.sum", "smsp__inst_executed_pipe_fma.sum",
            "smsp__issue_active.avg.pct_of_peak_sustained_active",
            "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
            "dram__throughput.avg.pct_of_peak_sustained_elapsed"]
GEOMETRY = ("launch__grid_size", "launch__block_size")
SUMS = ["gpu__time_duration.sum", "smsp__inst_executed.sum", "smsp__inst_executed_pipe_alu.sum", "smsp__inst_executed_pipe_fma.sum",
        "smsp__inst_executed_pipe_fmaheavy.sum", "smsp__inst_executed_pipe_fmalite.sum", "smsp__inst_executed_pipe_uniform.sum",
        "smsp__inst_executed_pipe_lsu.sum", "sm__inst_executed_pipe_tensor_op_gmma.sum", "dram__bytes_read.sum"]
STALL = ["barrier", "branch_resolving", "dispatch_stall", "drain", "gmma", "imc_miss", "lg_throttle", "long_scoreboard",
         "math_pipe_throttle", "membar", "mio_throttle", "misc", "no_instruction", "not_selected", "selected", "short_scoreboard",
         "sleeping", "tex_throttle", "wait"]
SM = "smsp__average_warps_issue_stalled_%s_per_issue_active.ratio"
STALL_GROUPS = OrderedDict([("MEM_FEED", ("long_scoreboard", "lg_throttle", "drain", "imc_miss", "tex_throttle")),
                            ("BARRIER_SYNC", ("barrier", "membar", "sleeping")), ("TENSOR_GMMA", ("gmma",)),
                            ("SMEM_MIO", ("short_scoreboard", "mio_throttle")), ("MATH_PIPE", ("math_pipe_throttle",)),
                            ("LATENCY_DEP", ("wait", "branch_resolving", "dispatch_stall", "no_instruction", "misc")),
                            ("SCHED", ("not_selected", "selected"))])
PC_CLASSES = OrderedDict([("MBAR_WAIT", ("SYNCS", "NANOSLEEP", "BRA", "BRX", "BSSY", "BSYNC", "WARPSYNC", "ELECT", "YIELD")),
                          ("BARRIER", ("BAR", "MEMBAR", "ERRBAR", "CCTL")),
                          ("GLOBAL_FEED", ("LDG", "STG", "RED", "ATOM", "ATOMG", "LDGSTS", "LDGDEPBAR", "DEPBAR", "UTMALDG",
                                           "UTMAPF", "UBLKCP", "UTMACCTL", "UTMACMDFLUSH", "LD", "ST")),
                          ("TENSOR", ("HGMMA", "HMMA", "WARPGROUP")), ("SMEM", ("LDS", "LDSM", "STS", "STSM")),
                          ("MATH_OTHER", None)])
PRIOR_RATIO = None
# ------------------------------------------------------------------------------------------------------------------------
# v2 (addendum, not decision constants): F8 split of the sealed MBAR_WAIT class; F4 identity; F3 units.
MBAR_SPLIT = OrderedDict([("SYNC_WAIT", ("SYNCS", "NANOSLEEP", "WARPSYNC", "ELECT", "YIELD")),
                          ("CONTROL_FLOW", ("BRA", "BRX", "BSSY", "BSYNC"))])
MANDATORY = (BASE,) + VARIANTS
FLUSH_MB = 512
SHAPE_T = {3: 16, 5: 32, 11: 256}
BIGM = 64
ID_COLS = ["ID", "Process ID", "Process Name", "Kernel Name", "Context", "Stream", "Device", "CC"]
RX_MOE = re.compile(r"^(?:void )?(?:okc::)?moe_fused<(?:\(bool\))?(0|1|true|false)>\((?:okc::)?Params\)$")
RX_MARK = re.compile(r"^(?:void )?klprof_mark(?:_[0-9A-Za-z_]*)?(?:\(.*\))?$")
TIME_NS = {"ns": 1.0, "nsecond": 1.0, "usecond": 1e3, "us": 1e3, "msecond": 1e6, "ms": 1e6, "second": 1e9, "s": 1e9}
FREQ_HZ = {"cycle/second": 1.0, "cycle/s": 1.0, "hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9, "cycle/msecond": 1e3,
           "cycle/usecond": 1e6, "cycle/nsecond": 1e9}
BYTES = {"byte": 1.0, "kbyte": 1e3, "mbyte": 1e6, "gbyte": 1e9, "tbyte": 1e12}
COUNT_UNITS = {"", "inst", "instruction", "warp", "cycle", "sector", "request"}
RATIO_UNITS = {"", "ratio", "inst", "warp", "inst/cycle", "warp/cycle"}


class Invalid(Exception):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def num(v):
    """Strict number: None for blank/non-numeric; NaN/Inf are returned as such and rejected by the domain checks."""
    s = str(v).replace(",", "").strip() if v is not None else ""
    if s == "" or s.lower() in ("n/a", "-"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def kind_of(metric):
    if metric == "gpu__time_duration.sum":
        return "time"
    if metric.endswith(".per_second"):
        return "freq"
    if metric.startswith("dram__bytes"):
        return "bytes"
    if "pct_of_peak" in metric:
        return "pct"
    if metric.endswith(".ratio") or metric.endswith("per_cycle_active"):
        return "ratio"
    return "count"


def unit_factor(metric, unit):
    """F3: unit metadata is validated and converted; unknown unit -> Invalid. Returns the multiplier to base units
    (ns for time, Hz for clocks, bytes, plain for counts/%/ratios)."""
    k, u = kind_of(metric), unit.strip()
    ul = u.lower()
    if k == "time":
        if ul in TIME_NS:
            return TIME_NS[ul]
    elif k == "freq":
        if ul in FREQ_HZ:
            return FREQ_HZ[ul]
    elif k == "bytes":
        if ul in BYTES:
            return BYTES[ul]
    elif k == "pct":
        if u == "%":
            return 1.0
    elif k == "ratio":
        if ul in RATIO_UNITS:
            return 1.0
    elif ul in COUNT_UNITS:
        return 1.0
    raise Invalid(f"unit '{u}' not accepted for {metric} ({k})")


def domain_ok(metric, v):
    if v is None or not math.isfinite(v):
        return False
    if metric in GEOMETRY:
        return not isinstance(v, bool) and v > 0 and v == math.floor(v)
    if metric in ("gpu__time_duration.sum", "sm__cycles_elapsed.avg.per_second", "smsp__inst_executed.sum",
                  "sm__cycles_elapsed.avg", "launch__grid_size", "launch__block_size"):
        return v > 0
    if kind_of(metric) == "pct":
        return 0 <= v <= 100.5
    return v >= 0


def read_raw(path, collected):
    """F3/F4 strict raw page: header with identity columns, units row, equal widths, unique contiguous IDs."""
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    hi = next((i for i, r in enumerate(rows) if r and r[0] == "ID"), None)
    if hi is None:
        raise Invalid("raw export has no ID header")
    hdr = rows[hi]
    if len(set(hdr)) != len(hdr):
        raise Invalid("duplicate raw columns")
    miss = [c for c in ID_COLS if c not in hdr]
    if miss:
        raise Invalid(f"raw export lacks identity columns {miss}")
    if hi + 1 >= len(rows) or rows[hi + 1][0] != "":
        raise Invalid("raw export lacks the units row (--print-units base)")
    units = dict(zip(hdr, rows[hi + 1]))
    data = rows[hi + 2:]
    if any(len(r) != len(hdr) for r in rows[hi + 1:]):
        raise Invalid("raw export row width != header width")
    out = []
    for r in data:
        if not re.fullmatch(r"\d+", r[0].strip()):
            raise Invalid(f"raw export: non-result row {r[:2]}")
        out.append({h: v for h, v in zip(hdr, r)})
    ids = [int(d["ID"]) for d in out]
    if len(set(ids)) != len(ids):
        raise Invalid("duplicate result IDs")
    if sorted(ids) != list(range(len(ids))):
        raise Invalid("result IDs not contiguous 0..n-1")
    out.sort(key=lambda d: int(d["ID"]))
    factors = {}
    for m in collected:
        if m in hdr and not m.startswith("launch__"):
            factors[m] = unit_factor(m, units.get(m, ""))
    return hdr, units, factors, out


def canon(name):
    n = name.strip()
    m = RX_MOE.match(n)
    if m:
        return "moe_fused<%d>" % (1 if m.group(1) in ("1", "true") else 0)
    if RX_MARK.match(n):
        return "klprof_mark"
    return None


def opcode(src):
    s = re.sub(r"^\s*@!?U?P\w+\s+", "", src.strip())
    return (s.split()[0] if s else "").split(".")[0]


def pc_class(op):
    for name, ops in PC_CLASSES.items():
        if ops is None or op in ops:
            return name
    return "MATH_OTHER"


def mbar_split(op):
    for name, ops in MBAR_SPLIT.items():
        if op in ops:
            return name
    return None


def sass_blocks(path):
    blocks, cur, hdr = [], None, None
    with open(path, newline="") as f:
        for r in csv.reader(f):
            if not r:
                continue
            if r[0] == "Kernel Name":
                cur = {"name": r[1] if len(r) > 1 else "?", "samples": Counter(), "split": Counter(), "total": 0.0,
                       "stall": Counter(), "bad": 0}
                blocks.append(cur)
                hdr = None
            elif r[0] == "Address":
                hdr = {h: i for i, h in enumerate(r)}
            elif cur is not None and hdr is not None and r[0].startswith("0x") and len(r) > 2:
                i = hdr.get("Warp Stall Sampling (All Samples)")
                if i is None or i >= len(r):
                    cur["bad"] += 1
                    continue
                s = num(r[i])
                if s is None or not math.isfinite(s) or s < 0:
                    if str(r[i]).strip() not in ("", "0"):
                        cur["bad"] += 1
                    continue
                if not s:
                    continue
                op = opcode(r[1])
                cur["samples"][pc_class(op)] += s
                sp = mbar_split(op)
                if sp:
                    cur["split"][sp] += s
                cur["total"] += s
                for h, j in hdr.items():
                    if h.startswith("stall_") and "(Not Issued)" not in h and j < len(r):
                        v = num(r[j])
                        if v and math.isfinite(v) and v > 0:
                            cur["stall"][h[6:]] += v
    return blocks


def check_job(out):
    p = os.path.join(out, "job_status.json")
    if not os.path.exists(p):
        raise Invalid("job_status.json missing (not a kpip_supervisor run)")
    js = json.load(open(p))
    if js.get("kpip") != "v2" or not js.get("run_id"):
        raise Invalid("job_status.json is not a KPIP v2 status")
    why = []
    if js.get("aborted"):
        why.append(f"job aborted: {js['aborted']}")
    if os.path.exists(os.path.join(out, "ABORTED")):
        why.append("ABORTED marker present: " + open(os.path.join(out, "ABORTED")).read().strip()[:200])
    arms = js.get("arms") or {}
    for x in MANDATORY:
        st = (arms.get(x) or {}).get("state")
        if st != "COLLECTED":
            why.append(f"mandatory arm {x} state {st}")
    st = (arms.get("A_rnx4w") or {}).get("state")
    if st not in ("COLLECTED", "SKIPPED_DEADLINE", "FAILED_CONTEXT") and not (st is None and js.get("reduced")):
        why.append(f"context arm A_rnx4w state {st}")
    for x, a in arms.items():
        if a.get("state") != "COLLECTED":
            continue
        for fn, h in (a.get("files") or {}).items():
            fp = os.path.join(out, fn)
            if not os.path.exists(fp) or sha256(fp) != h:
                why.append(f"{x}: {fn} hash differs from job_status")
    return js, why


def validate_driver_v22(m):
    """Bind v2.2 per-launch correctness and mapping receipts, never infer performance."""
    bad = []
    sha = lambda x: isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) is not None
    uint = lambda x: type(x) is int and x >= 0
    if m.get("driver") != "v2.2" or m.get("schema") != "kpip_drv_v22/1" or m.get("python_isolated") is not True:
        bad.append("v22 driver schema/isolation missing")
    events = ["prepare", "path_gate", "prechecks", "marker_jit", "warm", "receipt_baseline", "profiler_start",
              "profiler_stop", "profiled_checks", "post_fresh", "receipt_post"]
    if m.get("events") != events:
        bad.append("v22 execution phase order differs")
    want = [(i, L) for i in SHAPES for L in range(LAUNCHES)]
    checks = m.get("profiled_checks")
    if not isinstance(checks, list):
        checks = []
    pairs = []
    for r in checks:
        if not isinstance(r, dict):
            bad.append("v22 malformed profiled check")
            continue
        i, L = r.get("shape"), r.get("launch")
        pairs.append((i, L))
        if (type(i) is not int or type(L) is not int or (i, L) not in want
                or r.get("T") != SHAPE_T.get(i) or r.get("marker_grid") != i * 100 + L + 1
                or r.get("role") != "profiled" or r.get("numeric_ok") is not True
                or r.get("meta_unchanged") is not True or r.get("meta_diff") != [] or r.get("ok") is not True
                or not uint(r.get("raw_bytes")) or r["raw_bytes"] == 0 or not sha(r.get("raw_sha256"))):
            bad.append(f"v22 failed/malformed launch check {i}/{L}")
    if pairs != want:
        bad.append("v22 checked launch population missing/duplicate/foreign")
    counts = m.get("profiled_check_counts")
    if not isinstance(counts, dict):
        counts = {}
    for key in ("expected", "retained", "checked", "passed"):
        if type(counts.get(key)) is not int or counts[key] != len(want):
            bad.append(f"v22 check count {key}")
    if counts.get("failed") != [] or counts.get("population_exact") is not True or type(counts.get("warm_checked")) is not int or counts.get("warm_checked") != 0:
        bad.append("v22 check population/failed/warm accounting")
    for i in SHAPES:
        warm = (m.get("warm") or {}).get(str(i), {})
        post = (m.get("post_checks") or {}).get(str(i), {})
        if warm != {"calls": 2, "role": "warm", "profiled": False, "checked": False}:
            bad.append(f"v22 warm role/count idx {i}")
        if (type(post.get("profiled_launches_checked")) is not int or post.get("profiled_launches_checked") != LAUNCHES
                or post.get("meta_end_unchanged") is not True or post.get("meta_end_diff") != []
                or type(post.get("cache_history_rows_changed")) is not int or post.get("cache_history_rows_changed") != 0):
            bad.append(f"v22 final metadata/history check idx {i}")
    binary_sets = []
    for name in ("receipt_baseline", "receipt_post"):
        rec = m.get(name)
        if not isinstance(rec, dict) or not isinstance(rec.get("files"), dict) or rec.get("problems") != []:
            bad.append(f"v22 {name} absent/malformed/problems")
            binary_sets.append({})
            continue
        files = rec["files"]
        if type(rec.get("n_files")) is not int or rec["n_files"] != len(files):
            bad.append(f"v22 {name} file count")
        hashed = {}
        for path, r in files.items():
            if not isinstance(path, str) or not isinstance(r, dict):
                bad.append(f"v22 {name} file malformed")
                continue
            if r.get("hashed") is True:
                if (r.get("identity_ok") is not True or r.get("deleted") is not False
                        or not uint(r.get("inode")) or r["inode"] == 0 or not uint(r.get("size"))
                        or not sha(r.get("sha256")) or not isinstance(r.get("dev"), str)):
                    bad.append(f"v22 {name} binary identity {path}")
                hashed[path] = {k: r.get(k) for k in ("dev", "inode", "deleted", "identity_ok", "hashed", "sha256", "size")}
        if not hashed or type(rec.get("n_hashed")) is not int or rec["n_hashed"] != len(hashed):
            bad.append(f"v22 {name} hashed population")
        binary_sets.append(hashed)
    if binary_sets[0] != binary_sets[1]:
        bad.append("v22 loaded binary identities changed")
    mid = m.get("receipt_mid")
    if not isinstance(mid, dict) or mid.get("fail") != [] or not uint(mid.get("n_files")):
        bad.append("v22 mid mapping receipt absent/fails")
    if m.get("receipt_diff") != [] or m.get("receipt_fail") not in (None, []):
        bad.append("v22 final mapping receipt fails")
    main = m.get("ext_main") or {}
    b = binary_sets[0].get(main.get("realpath"), {})
    if (main.get("mapped") is not True or main.get("identity_ok") is not True or not b
            or main.get("sha256") != b.get("sha256") or main.get("mapped_sha256") != b.get("sha256")
            or main.get("mapped_inode") != b.get("inode") or main.get("mapped_dev") != b.get("dev")):
        bad.append("v22 main extension not bound to loaded mapping")
    if not isinstance(m.get("receipt_scope"), str) or not m["receipt_scope"].strip():
        bad.append("v22 GPU code receipt scope missing")
    return bad


def load_arm(out, arm, js, collected, avail_missing):
    a = {"arm": arm, "valid": True, "why": [], "cells": {}, "notes": []}
    mp = os.path.join(out, arm + ".manifest.json")
    rp = os.path.join(out, arm + ".raw.csv")
    if not os.path.exists(mp) or not os.path.exists(rp):
        a["valid"] = False
        a["why"].append("missing manifest or raw export")
        return a
    man = json.load(open(mp))
    a["man"] = man
    W = a["why"]
    W.extend(validate_driver_v22(man))
    # F4/F5 manifest identity
    if man.get("kpip") != "v2" or man.get("run_id") != js.get("run_id"):
        W.append(f"manifest run id {man.get('run_id')} != job {js.get('run_id')}")
    if man.get("label") != arm or not str(man.get("arm", "")).endswith(f"arms/{arm}.py"):
        W.append(f"manifest label/path {man.get('label')} {man.get('arm')} != {arm}")
    if man.get("md5") != PINS[arm]:
        W.append(f"md5 {man.get('md5')} != pin")
    if "H200" not in str(man.get("gpu")) or man.get("cc") != "9.0":
        W.append(f"gpu {man.get('gpu')} cc {man.get('cc')} (want H200, 9.0)")
    if man.get("flush_mb") != FLUSH_MB or man.get("launches") != LAUNCHES or man.get("shapes") != list(SHAPES):
        W.append(f"frozen config differs: flush {man.get('flush_mb')} launches {man.get('launches')} shapes {man.get('shapes')}")
    if man.get("status") != "done" or man.get("path_gate"):
        W.append(f"driver status {man.get('status')} path_gate {man.get('path_gate')}")
    if man.get("exts_pre") != man.get("exts_post") or not man.get("exts_pre"):
        W.append("extension receipts missing or changed during the run")
    if (man.get("prepare_s") or 0) > PREPARE_LIMIT_S:
        a["notes"].append(f"NOTE prepare {man.get('prepare_s')} s > {PREPARE_LIMIT_S} s (incl. cold extension build)")
    for i in SHAPES:
        c = (man.get("checks") or {}).get(str(i)) or {}
        pc = (man.get("post_checks") or {}).get(str(i)) or {}
        if not (c.get("timed_ok") is True and c.get("fresh_ok") is True):
            W.append(f"reference pre-check not PASS at idx {i}")
        if not (pc.get("profiled_ok") is True and pc.get("post_fresh_ok") is True):
            W.append(f"post-profile check not PASS at idx {i}")
    if arm != "A_rnx4w":
        if man.get("moe_layout") != "wgs_only" or man.get("kperm3") != 1 or man.get("path_class") != "normal_wgs":
            W.append(f"layout {man.get('moe_layout')} kperm3={man.get('kperm3')} path={man.get('path_class')}")
    okc = man.get("okc_runs") or {}
    order = man.get("order") or []
    want = [(i, L) for i in SHAPES for L in range(LAUNCHES)]
    if [(o.get("shape"), o.get("launch")) for o in order] != want or \
            any(o.get("marker_grid") != o.get("shape") * 100 + o.get("launch") + 1 for o in order):
        W.append("driver order/marker identity != sealed shapes x launches")
        order = [{"shape": i, "launch": L, "marker_grid": i * 100 + L + 1} for i, L in want]
    # F3/F4 raw
    try:
        hdr, units, fac, rows = read_raw(rp, collected)
    except Invalid as ex:
        W.append(f"raw: {ex}")
        a["valid"] = False
        return a
    miss = [m for m in REQUIRED + list(GEOMETRY) if m in avail_missing or m not in hdr]
    if miss:
        W.append("REQUIRED metric UNAVAILABLE: " + ", ".join(miss))
    if "launch__grid_size" not in hdr:
        W.append("launch__grid_size missing: marker identity unverifiable")
    pids = {r["Process ID"] for r in rows}
    if pids != {str(man.get("pid"))}:
        W.append(f"process ids {sorted(pids)} != driver pid {man.get('pid')}")
    if len({r["Device"] for r in rows}) != 1 or {r["CC"] for r in rows} != {"9.0"}:
        W.append(f"device/CC not single 9.0: {sorted({(r['Device'], r['CC']) for r in rows})}")
    if len({r["Context"] for r in rows}) != 1:
        W.append("more than one CUDA context in the report")
    moe_streams = {r["Stream"] for r in rows if (canon(r["Kernel Name"]) or "").startswith("moe")}
    if len(moe_streams) > 1:
        W.append(f"moe_fused on more than one stream {sorted(moe_streams)}")
    vals = []
    for r in rows:
        c = canon(r["Kernel Name"])
        if c is None:
            W.append(f"foreign kernel in report: ID {r['ID']} {r['Kernel Name'][:80]}")
            continue
        v = {"ID": r["ID"], "canon": c}
        if c == "klprof_mark":
            v["grid"] = num(r.get("launch__grid_size"))
        else:
            # Launch metadata has count units supplied by LaunchStats, not counter-unit factors.
            for m in GEOMETRY:
                v[m] = num(r.get(m))
                if not domain_ok(m, v[m]):
                    W.append(f"ID {r['ID']}: REQUIRED {m} = '{r.get(m)}' is not a finite positive integer")
            for m in fac:
                x = num(r.get(m))
                v[m] = x * fac[m] if x is not None else None
            for m in REQUIRED:
                if m in hdr and not domain_ok(m, v.get(m)):
                    W.append(f"ID {r['ID']}: REQUIRED {m} = '{r.get(m)}' fails presence/finite/domain")
            for m in fac:
                if m not in REQUIRED and v.get(m) is not None and not domain_ok(m, v[m]):
                    W.append(f"ID {r['ID']}: {m} = '{r.get(m)}' fails finite/domain")
        vals.append(v)
    groups, cur = [], None
    for v in vals:
        if v["canon"] == "klprof_mark":
            cur = {"grid": v["grid"], "rows": []}
            groups.append(cur)
        else:
            if cur is None:
                W.append("moe_fused result before the first marker")
                continue
            cur["rows"].append(v)
    a["groups_n"] = len(groups)
    if len(groups) != len(want):
        W.append(f"population: {len(groups)} marker groups, want {len(want)}")
    for gi, g in enumerate(groups[:len(want)]):
        o = order[gi]
        i = o["shape"]
        if g["grid"] != o["marker_grid"]:
            W.append(f"group {gi}: marker grid {g['grid']} != expected {o['marker_grid']} (foreign/misaligned marker)")
        k = okc.get(str(i))
        if not isinstance(k, int) or k < 1 or len(g["rows"]) != k:
            W.append(f"group {gi} idx {i}: {len(g['rows'])} moe_fused results != counted okc_run/call {k}")
        tmpl = "moe_fused<%d>" % (1 if SHAPE_T[i] >= BIGM else 0)
        if any(r["canon"] != tmpl for r in g["rows"]):
            W.append(f"group {gi} idx {i}: template {sorted({r['canon'] for r in g['rows']})} != {tmpl}")
    # F4 source association
    blocks, a["sass_note"] = [], ""
    sp = os.path.join(out, arm + ".sass.csv")
    if os.path.exists(sp) and os.path.getsize(sp) > 0:
        blocks = sass_blocks(sp)
        if len(blocks) != len(rows) or any(canon(b["name"]) != canon(r["Kernel Name"]) for b, r in zip(blocks, rows)) \
                or any(b["bad"] for b in blocks):
            blocks = []
            a["sass_note"] = "source blocks not associated 1:1 by canonical name with raw results: PC attribution UNAVAILABLE"
        elif len({canon(r["Kernel Name"]) for r in rows}) != len(rows):
            # Equal function names cannot bind a source block to its raw result ID.
            # Preserve the source export but never assign repeated-name samples by order.
            blocks = []
            a["sass_note"] = "repeated canonical names without validated cross-export result IDs: shape-specific PC attribution UNAVAILABLE"
    else:
        a["sass_note"] = "no source export: PC attribution UNAVAILABLE"
    bmap = {r["ID"]: b for r, b in zip(rows, blocks)}
    for gi, g in enumerate(groups[:len(want)]):
        i, L = want[gi]
        if not g["rows"]:
            continue
        rec = {"k": len(g["rows"]), "launch": L}
        for m in SUMS:
            vs = [r.get(m) for r in g["rows"]]
            rec[m] = sum(vs) if all(v is not None for v in vs) else None
        dur = [r.get("gpu__time_duration.sum") for r in g["rows"]]
        tot = sum(dur) if all(d and d > 0 for d in dur) else None
        for m in fac:
            if m in SUMS:
                continue
            vs = [r.get(m) for r in g["rows"]]
            if any(v is None for v in vs) or tot is None:
                rec[m] = None
            elif len(vs) == 1:
                rec[m] = vs[0]
            else:   # descriptive duration-weighted combination within one call (k > 1 only); labelled in the output
                rec[m] = sum(v * d for v, d in zip(vs, dur)) / tot
        rec["clocks"] = [r.get("sm__cycles_elapsed.avg.per_second") for r in g["rows"]]
        pcs, spl, st = Counter(), Counter(), Counter()
        for r in g["rows"]:
            b = bmap.get(r["ID"])
            if b:
                pcs.update(b["samples"])
                spl.update(b["split"])
                st.update(b["stall"])
        rec["pc"], rec["pc_split"], rec["pc_stall"] = pcs, spl, st
        a["cells"].setdefault(i, []).append(rec)
    for i in SHAPES:
        recs = a["cells"].get(i) or []
        if len(recs) != LAUNCHES:
            W.append(f"idx {i}: {len(recs)} launches, want {LAUNCHES}")
            continue
        d = [r["gpu__time_duration.sum"] for r in recs]
        if any(x is None or not x > 0 for x in d):
            W.append(f"idx {i}: duration missing/non-positive")
            continue
        spread = max(d) / min(d) - 1
        if spread > SPREAD_MAX:
            a["notes"].append(f"DIAGNOSTIC ONLY idx {i}: within-cell spread {100 * spread:.2f}% > {100 * SPREAD_MAX:.0f}%")
    a["valid"] = not W
    return a


def med(recs, m):
    v = [r.get(m) for r in recs]
    return statistics.median(v) if v and None not in v else None


def stall_shares_median(recs):
    """F8: per-metric medians over launches; missing reasons are NOT zero: coverage n/19 is reported, shares are over the
    reasons present (denominator returned)."""
    vals = OrderedDict((s, med(recs, SM % s)) for s in STALL)
    present = {s: v for s, v in vals.items() if v is not None}
    tot = sum(present.values())
    if not present or not tot > 0:
        return None
    groups = OrderedDict()
    for g, ss in STALL_GROUPS.items():
        have = [s for s in ss if s in present]
        groups[g] = (100 * sum(present[s] for s in have) / tot) if have else None
    return groups, vals, tot, len(present)


def run(out, jpath):
    print(f"# KPIP v2 analysis for {out} (rule: PREREG.md + PREREG_ADDENDUM_V2.md; sealed constants unchanged)")
    js, job_why = check_job(out)
    print(f"  run_id {js.get('run_id')}  reduced={js.get('reduced')}")
    collected = []
    mc = os.path.join(out, "metrics_collected.txt")
    if os.path.exists(mc):
        collected = [m for m in open(mc).read().strip().split(",") if m]
    else:
        job_why.append("metrics_collected.txt missing")
    avail_missing = set()
    ap = os.path.join(out, "metrics_avail.txt")
    if os.path.exists(ap):
        for ln in open(ap):
            p = ln.split()
            if len(p) >= 2 and p[0] == "UNAVAILABLE":
                avail_missing.add(p[1])
    if avail_missing:
        print("  UNAVAILABLE metrics: " + ", ".join(sorted(avail_missing)))
    for w in job_why:
        print(f"  JOB: {w}")
    ran = [x for x in (BASE,) + VARIANTS + CONTEXT if ((js.get("arms") or {}).get(x) or {}).get("state") == "COLLECTED"]
    arms = {x: load_arm(out, x, js, collected, avail_missing) for x in ran}
    clocks = [c for a in arms.values() for recs in a["cells"].values() for r in recs for c in r["clocks"]
              if c is not None and math.isfinite(c) and c > 0]
    res = {"run_id": js.get("run_id"), "cells": {}, "diagnostics": {}, "headroom": {}, "job_why": job_why}
    if clocks:
        cm = statistics.median(clocks)
        res["sm_clock_median_hz"] = cm
        print(f"  SM clock (ncu sm__cycles_elapsed.avg.per_second): median {cm / 1e6:.1f} MHz, min {min(clocks) / 1e6:.1f}, "
              f"max {max(clocks) / 1e6:.1f}  (diagnostic spread +-{100 * CLOCK_TOL:.0f}% of job median; NOT an absolute lock "
              f"check - see p4_clocks.txt, diagnostic)")
        for a in arms.values():
            bad = [c for recs in a["cells"].values() for r in recs for c in r["clocks"] if c and abs(c / cm - 1) > CLOCK_TOL]
            if bad:
                a["notes"].append(f"DIAGNOSTIC ONLY {len(bad)} results with SM clock off the job median by > {100 * CLOCK_TOL:.0f}%")
    print("\n## validity")
    for x, a in arms.items():
        m = a.get("man", {})
        print(f"  {x:16s} {'VALID' if a['valid'] else 'INVALID'}  prepare={m.get('prepare_s')}s okc_run/call={m.get('okc_runs')} "
              f"groups={a.get('groups_n')} ext={os.path.basename(str((m.get('ext_main') or {}).get('path')))} "
              f"{a.get('sass_note', '')} {' '.join(a['notes'])}")
        for w in a["why"][:40]:
            print(f"      - {w}")
        if len(a["why"]) > 40:
            print(f"      - ... {len(a['why']) - 40} more")
    print("\n## cells - PROFILER DIAGNOSTICS (serial eager ncu replay; durations are NOT timing evidence, F7)")
    print(f"  {'arm':16s} {'shape':5s} {'k':>2s} {'ncu_dur_us':>10s} {'ncu_r_vs_B':>10s} {'ALU_inst':>10s} {'dALU':>7s} "
          f"{'FMA_inst':>10s} {'dFMA':>7s} {'dTOT':>7s} {'issue%':>6s} {'mathT':>6s} {'longSB':>6s} {'dram%':>5s}")
    for x, a in arms.items():
        for i, tag in SHAPES.items():
            recs = a["cells"].get(i)
            if not recs:
                continue
            b = (arms.get(BASE) or {"cells": {}})["cells"].get(i) or []
            d = med(recs, "gpu__time_duration.sum")
            db = med(b, "gpu__time_duration.sum") if b else None

            def rel(m):
                v, vb = med(recs, m), (med(b, m) if b else None)
                return (v / vb - 1) if v is not None and vb else None
            c = {"k": recs[0]["k"], "ncu_dur_us": d / 1e3 if d else None, "ncu_r": (d / db) if d and db else None,
                 "ncu_launch_durs_ns": [r["gpu__time_duration.sum"] for r in recs],
                 "dALU": rel("smsp__inst_executed_pipe_alu.sum"), "dFMA": rel("smsp__inst_executed_pipe_fma.sum"),
                 "dTOT": rel("smsp__inst_executed.sum"), "per_launch": [{m: r.get(m) for m in SUMS} for r in recs]}
            for m in ("smsp__inst_executed_pipe_alu.sum", "smsp__inst_executed_pipe_fma.sum", "smsp__inst_executed.sum",
                      "smsp__issue_active.avg.pct_of_peak_sustained_active", SM % "math_pipe_throttle", SM % "long_scoreboard",
                      "dram__throughput.avg.pct_of_peak_sustained_elapsed", "sm__cycles_active.avg"):
                c[m] = med(recs, m)
            res["cells"].setdefault(x, {})[tag] = c
            f = lambda v, s="{:.1f}": (s.format(v) if v is not None else "-")  # noqa: E731
            pct = lambda v: (100 * v) if v is not None else None  # noqa: E731
            print(f"  {x:16s} {tag:5s} {c['k']:2d} {f(c['ncu_dur_us'], '{:.2f}'):>10s} {f(c['ncu_r'], '{:.4f}'):>10s} "
                  f"{f(c['smsp__inst_executed_pipe_alu.sum'], '{:.4g}'):>10s} {f(pct(c['dALU']), '{:+.2f}'):>7s} "
                  f"{f(c['smsp__inst_executed_pipe_fma.sum'], '{:.4g}'):>10s} {f(pct(c['dFMA']), '{:+.2f}'):>7s} "
                  f"{f(pct(c['dTOT']), '{:+.2f}'):>7s} {f(c['smsp__issue_active.avg.pct_of_peak_sustained_active']):>6s} "
                  f"{f(c[SM % 'math_pipe_throttle'], '{:.2f}'):>6s} {f(c[SM % 'long_scoreboard'], '{:.2f}'):>6s} "
                  f"{f(c['dram__throughput.avg.pct_of_peak_sustained_elapsed']):>5s}")
    print("\n## swap-arm observations (DESCRIPTIVE ONLY; screen labels, promotion, parking and preference are disabled in v2, F7/F8)")
    for x in VARIANTS:
        a, b = arms.get(x), arms.get(BASE)
        if not a or not b or not a["valid"] or not b["valid"]:
            print(f"  {x:8s} not reported (arm or base B not VALID)")
            continue
        cx, cb = res["cells"][x], res["cells"][BASE]
        obs = {t: {"ncu_r": cx[t]["ncu_r"], "ncu_sep": max(cx[t]["ncu_launch_durs_ns"]) < min(cb[t]["ncu_launch_durs_ns"]),
                   "dALU": cx[t]["dALU"], "dFMA": cx[t]["dFMA"],
                   "dALU_le_minus_2pct": cx[t]["dALU"] is not None and cx[t]["dALU"] <= -MECH_ALU_DROP} for t in cx}
        res["diagnostics"][x] = obs
        print(f"  {x:8s} " + "  ".join(
            f"{t}: ncu_r={o['ncu_r']:.4f} sep={int(o['ncu_sep'])} dALU={100 * o['dALU']:+.2f}% "
            f"dFMA={100 * o['dFMA']:+.2f}% whole-kernel-ALU-drop>=2%={int(o['dALU_le_minus_2pct'])}"
            for t, o in obs.items() if o["dALU"] is not None and o["dFMA"] is not None and o["ncu_r"] is not None))
    print("  (whole-kernel counts do not isolate the K-permutation stage; no causal or speed conclusion follows from this table)")
    print("\n## headroom readout (DESCRIPTIVE ONLY; per-metric medians over 3 launches; stall coverage and PC sample counts shown)")
    for x, a in arms.items():
        for i, tag in SHAPES.items():
            recs = a["cells"].get(i)
            if not recs:
                continue
            ss = stall_shares_median(recs)
            issue = med(recs, "smsp__issue_active.avg.pct_of_peak_sustained_active")
            alu = med(recs, "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active")
            dram = med(recs, "dram__throughput.avg.pct_of_peak_sustained_elapsed")
            pcs, spl = Counter(), Counter()
            for r in recs:
                pcs.update(r["pc"])
                spl.update(r["pc_split"])
            pt = sum(pcs.values())
            pcsh = OrderedDict((k, 100 * pcs[k] / pt) for k in PC_CLASSES) if pt else None
            spsh = OrderedDict((k, 100 * spl[k] / pt) for k in MBAR_SPLIT) if pt else None
            cov = ss[3] if ss else 0
            mathv = med(recs, SM % "math_pipe_throttle")
            mathshare = 100 * mathv / ss[2] if ss and mathv is not None else None
            tags = []
            g = ss[0] if ss else {}
            if (g.get("MEM_FEED") or 0) >= 40 or (pcsh and spsh["SYNC_WAIT"] + pcsh["GLOBAL_FEED"] >= 40):
                tags.append("FEED")
            if (g.get("BARRIER_SYNC") or 0) >= 25 or (pcsh and pcsh["BARRIER"] >= 25):
                tags.append("SYNC")
            if (mathshare or 0) >= 25 and (alu or 0) >= 70:
                tags.append("MATH")
            if (dram or 0) >= 80:
                tags.append("HBM_ROOF")
            if (g.get("SCHED") or 0) >= 30 or (issue or 0) >= 70:
                tags.append("ISSUE")
            if not pcsh:
                tags = [t + "(counters only)" for t in tags]
            if cov < len(STALL):
                tags = [t + f"(partial {cov}/{len(STALL)})" for t in tags]
            h = {"idle_issue_pct": (100 - issue) if issue is not None else None, "alu_pipe_pct": alu, "dram_pct": dram,
                 "stall_coverage": f"{cov}/{len(STALL)}", "stall_denominator": ss[2] if ss else None,
                 "stall_groups_pct": ss[0] if ss else None, "stall_medians": ss[1] if ss else None,
                 "pc_samples_total": pt, "pc_classes_pct_sealed": pcsh, "pc_mbar_split_pct": spsh, "tags": tags or ["NONE"]}
            res["headroom"].setdefault(x, {})[tag] = h
            f = lambda v: f"{v:.1f}" if v is not None else "-"  # noqa: E731
            print(f"  {x:16s} {tag:5s} idle_issue={f(h['idle_issue_pct'])}% ALUpipe={f(alu)}% dram={f(dram)}% "
                  f"stall_cov={h['stall_coverage']} pc_samples={pt:.0f} tags={','.join(h['tags'])}")
            if ss:
                print("      counters: " + "  ".join(f"{k}={f(v)}%" for k, v in ss[0].items()))
            if pcsh:
                print("      PC samples: " + "  ".join(f"{k}={v:.1f}%" for k, v in pcsh.items())
                      + "  | MBAR_WAIT split: " + "  ".join(f"{k}={v:.1f}%" for k, v in spsh.items()))
    why = list(job_why)
    for x, a in arms.items():
        if not a["valid"]:
            why.append(f"{x} INVALID [" + " | ".join(str(w)[:110] for w in a["why"][:2]) + "]")
    for x in MANDATORY:
        if x not in arms:
            why.append(f"{x} not collected")
    res["status"] = "RAW_COLLECTED" if not why else "INVALID"
    res["why"] = why
    json.dump(res, open(jpath, "w"), indent=1, default=str)
    print(f"\n(json: {jpath})")
    return why


def main():
    if len(sys.argv) < 2:
        print("usage: prof_analyze_v2.py OUT_DIR [--json PATH]")
        print("KPIP ANALYZE INVALID usage")
        return 3
    out = sys.argv[1]
    jpath = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else os.path.join(out, "verdict.json")
    try:
        why = run(out, jpath)
    except Invalid as ex:
        why = [str(ex)]
    except Exception:  # noqa: BLE001  - any parser crash is an INVALID result, never rc 1 / rc 0
        traceback.print_exc(file=sys.stdout)
        why = ["analyzer exception"]
    sys.stdout.flush()
    if why:
        print("KPIP ANALYZE INVALID " + "; ".join(why)[:600], flush=True)
        return 3
    print("KPIP ANALYZE RAW_COLLECTED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
