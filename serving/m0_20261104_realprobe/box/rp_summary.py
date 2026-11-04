#!/usr/bin/env python3
"""Real-weight probe, ROUND 3: the ONE strict validator (stdlib only). PREREG_v3.md section 3 is its specification.

  python3 -I serving/m0_20261104_realprobe/box/rp_summary.py --results <results dir>

Every record type has an explicit schema (exact required fields, type and range, exact arm identity, exact frozen define
tuples); every verdict-like field a producer writes is RE-DERIVED here from the raw measurements and must agree. Any
violation is INVALID evidence. COMPLETE is reachable only when every question's full inventory validates and nothing
blocks. Stage verdicts are never evidence. Logs are scanned whole. Writes SUMMARY.json and REPORT.md.

Exit: 0 NO BLOCKER, COMPLETE; 1 BLOCKER or INVALID evidence (stop the first check); 4 fetch failed closed (tell T3);
3 INCOMPLETE (not a pass).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

MAN = Path(__file__).resolve().parent.parent / "manifest"
# ------------------------------------------------------------------------------------------------ sealed constants
STAGES = (("01_q5build", "q5build"), ("01b_stockwarm", "stockwarm"), ("02_q1", "q1"), ("03_q3", "q3"), ("04_q2", "q2"),
          ("05_q4", "q4"), ("06_q5nonroot", "q5nonroot"))
REQUIRED = ("q5build", "stockwarm", "q1", "q3", "q2", "q4")
ILLEGAL = re.compile(r"illegal memory access|an illegal instruction|unspecified launch failure|misaligned address|CUDA error|"
                     r"cudaErrorLaunchFailure|device-side assert", re.I)
OOM = re.compile(r"out of memory|OutOfMemoryError|CUDA_ERROR_OUT_OF_MEMORY", re.I)
RANKS = list(range(8))
Q1_LAYERS, Q1_FIRST = (1, 2, 31, 59), 1
FULL_T = (1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 32, 128, 256, 385, 400)
SHORT_T, ISO_T = (16, 128), (32, 128)
FULL_LABELS = [f"T{t}" for t in FULL_T] + ["T<8 pooled"] + [f"iso{t}" for t in ISO_T] + ["empty"]
SHORT_LABELS = [f"T{t}" for t in SHORT_T] + [f"iso{t}" for t in ISO_T] + ["empty"]
ROW_TOL, BATCH_TOL, EXPERT_TOL, POOLED_TOL = 5.2e-3, 1.2e-3, 2.8e-3, 1.0e-3
NATIVES = sorted(["gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2", "down_proj", "down_proj_weight_scale",
                  "down_proj_weight_scale_2"])
MAIN = ["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1"]
ARM_A = {"default": (True, False), "swapped": (False, True)}
WIDTHS = (1, 4, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256)
ORACLE_T = (1, 8, 32, 128, 256)
Q3_CASES = [f"{f}{t}" for f in ("R", "E") for t in WIDTHS] + ["iso32R", "iso128R"]
Q4_T = (24, 40, 48, 56, 80, 96, 112, 144, 160, 176, 192, 208, 224, 240)
Q4_PLAN = [("board", lo, "default") for lo in range(0, 256, 32)] + [("board", 0, "swapped"), ("board", 224, "swapped"),
           ("late", 96, "default"), ("late", 96, "swapped"), ("early", 96, "default")]
Q4_UNI = {("board", "default"), ("late", "default"), ("late", "swapped")}
STOCK_FLOOR_B, STOCK_FLOOR_R, AA_MULT, BIT_MARGIN, MEDIAN_MAX = 1.5e-3, 7.5e-3, 4.0, 0.10, 1e-3
SOAK_N, SOAK_K, SOAK_SYNCED, SOAK_SYNCED_MAX, SOAK_ORACLE_MAX = 300, 8, 3, 1e-3, 1.5 * 1.2e-3
STOCKWARM_T = (1, 4, 8, 16, 24, 32, 64, 128, 256)
Q5_FWD_T, Q1_FWD_T = (1, 8, 32, 256), (1, 8, 256)
POST_NORM_EPS = 1e-8


def pair(build: str, config: str = "default") -> list:
    """The frozen module's exact (main, small) define tuples (_module_defines), for a build and an Arm A configuration."""
    suf = (["-DOKC_PRMTSC=1"] if build in ("SC6", "PRMT") else []) + (["-DOKC_SC6W=1"] if build == "SC6" else [])
    return [MAIN + suf + ([] if on else ["-DOKC_WGSDAI=0"]) + ["-DOKC_MRND=2", "-DOKC_DET=1"] for on in ARM_A[config]]


# ------------------------------------------------------------------------------------------------ schema primitives
def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def is_num(v):
    return (is_int(v) or isinstance(v, float)) and math.isfinite(v)


TYPES = {"int": is_int, "int0": lambda v: is_int(v) and v >= 0, "pos": lambda v: is_num(v) and v > 0, "num": is_num,
         "num0": lambda v: is_num(v) and v >= 0,
         "p01": lambda v: is_num(v) and 0 <= v <= 1, "bool": lambda v: isinstance(v, bool), "str": lambda v: isinstance(v, str),
         "list": lambda v: isinstance(v, list), "dict": lambda v: isinstance(v, dict), "nstr": lambda v: v is None or isinstance(v, str),
         "numnan": lambda v: v is None or isinstance(v, (int, float)) and not isinstance(v, bool),
         "real": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)}   # NaN / inf allowed: a gate then fails closed


class Ev:
    def __init__(self):
        self.B, self.X, self.T3, self.I, self.R = [], [], [], [], []


def need(ev: Ev, rec, spec: dict, where: str) -> bool:
    """Every field of spec present with its type (a kind name, or a ("eq", value) / ("in", values) identity)."""
    if not isinstance(rec, dict):
        ev.X.append(f"{where}: not a record")
        return False
    bad = []
    for k, kind in spec.items():
        if k not in rec:
            bad.append(f"{k} missing")
        elif isinstance(kind, tuple):
            if (kind[0] == "eq" and rec[k] != kind[1]) or (kind[0] == "in" and rec[k] not in kind[1]):
                bad.append(f"{k}={rec[k]!r} (want {kind[1]!r})")
        elif not TYPES[kind](rec[k]):
            bad.append(f"{k}={str(rec[k])[:40]!r} not {kind}")
    if bad:
        ev.X.append(f"{where}: {'; '.join(bad[:6])}")
    return not bad


def keyed(ev: Ev, items, keyf, expected, where: str):
    """{key: record} for exactly the expected keys; duplicates / unexpected keys are INVALID; missing keys returned."""
    out = {}
    if not isinstance(items, list):
        ev.X.append(f"{where}: record list missing")
        return out, list(expected)
    for it in items:
        try:
            k = keyf(it)
        except Exception:  # noqa: BLE001
            ev.X.append(f"{where}: a record without its key fields")
            continue
        if k in out:
            ev.X.append(f"{where}: duplicate {k}")
        elif k not in expected:
            ev.X.append(f"{where}: unexpected {k}")
        else:
            out[k] = it
    return out, [k for k in expected if k not in out]


def agree(ev: Ev, where: str, field: str, recorded, derived) -> bool:
    if recorded != derived:
        ev.X.append(f"{where}: producer {field}={str(recorded)[:80]!r} != re-derived {str(derived)[:80]!r}")
        return False
    return True


def ooms(*texts) -> bool:
    return any(OOM.search(str(t or "")) for t in texts)


def fmt(v, spec=".3e"):
    return format(v, spec) if is_num(v) else str(v)


# ------------------------------------------------------------------------------------------------ stages and logs
def stage_state(root: Path, d: str, name: str) -> dict:
    sd = root / d
    st = {"stage": name, "dir": d}
    if (root / f"{d}.skipped").exists():
        return dict(st, state="SKIPPED", why=(root / f"{d}.skipped").read_text().strip()[:200])
    if not sd.exists():
        return dict(st, state="NOT RUN")
    txt = (sd / "exitcode").read_text().strip() if (sd / "exitcode").exists() else ""
    st["rc"] = int(txt) if txt.lstrip("-").isdigit() else None
    prog = (sd / "run/progress.txt").read_text().splitlines() if (sd / "run/progress.txt").exists() else []
    st["progress"] = prog[0] if prog else None
    try:
        js = json.loads((sd / f"run/stage_{name}.json").read_text())
    except Exception:  # noqa: BLE001
        js = None
    st["record"] = js
    st["error"] = js.get("error") if isinstance(js, dict) else None
    if st["rc"] in (124, 137):
        st["state"] = "CAPPED-WAITING" if (st["progress"] or "").startswith("wait:") else "HANG"
    elif st["rc"] is None:
        st["state"] = "NO EXIT CODE"
    elif st["rc"] != 0 or (isinstance(js, dict) and js.get("verdict") == "CRASH"):
        st["state"] = "CRASH"
    elif not isinstance(js, dict) or js.get("stage") != name or not isinstance(js.get("verdict"), str) or not isinstance(js.get("ended_utc"), str):
        st["state"] = "NO RECORD"
    else:
        st["state"] = "OK"
    return st


def check_stages(ev: Ev, root: Path, states: dict) -> None:
    for name in REQUIRED:
        st = states[name]
        s = st["state"]
        if s == "HANG":
            ev.B.append(f"B1 hang: stage {name} killed by its cap during '{st.get('progress')}'")
        elif s in ("CRASH", "NO EXIT CODE"):
            ev.B.append(f"B1 crash{' (reads as OOM)' if ooms(st.get('error')) else ''}: stage {name} rc {st.get('rc')}: {str(st.get('error'))[:200]}")
        elif s == "NO RECORD":
            ev.X.append(f"stage {name}: exit 0 without a valid stage record (stage / verdict / ended_utc)")
        elif s != "OK":
            ev.I.append(f"stage {name} {s}{' (' + str(st.get('progress') or st.get('why') or '') + ')'}")
    nr = states["q5nonroot"]
    rec = nr.get("record") if isinstance(nr.get("record"), dict) else {}
    ev.R.append(f"non-root control (report only): {nr['state']}; {rec.get('outcome')} in {rec.get('seconds')} s; {rec.get('process')}")
    for d, name in STAGES:
        for f in sorted((root / d).rglob("*.log")) if (root / d).exists() else []:
            m = ILLEGAL.search(f.read_text(errors="replace"))
            if m:
                ev.B.append(f"B1 illegal access / CUDA error text (whole-file scan) in {f.relative_to(root)}: '{m.group(0)}'")
                break


# ------------------------------------------------------------------------------------------------ Q5 and stock warm-up
def check_q5(ev: Ev, rec) -> None:
    w = "Q5"
    if isinstance(rec, dict) and str(rec.get("verdict", "")).startswith("NOT RUN"):
        ev.I.append(f"Q5 not answered: {rec.get('verdict')}")
        return
    if not need(ev, rec, {"verdict": "str", "ranks": "list", "ready_ranks": "list", "t_go": "num", "memory_gate": "dict", "memory": "dict",
                          "build_root": "str", "libraries": "list", "libraries_under_build_root": "bool", "builds_selected": "list",
                          "build_failure_ranks": "list", "oom_ranks": "list"}, w):
        return
    ranks, miss = keyed(ev, rec["ranks"], lambda x: x["rank"], RANKS, "Q5 ranks")
    for r in miss:
        ev.B.append(f"B6 Q5 rank {r}: no record")
    fast = 0
    for r, x in sorted(ranks.items()):
        t = f"Q5 rank {r}"
        if not (is_int(x.get("rc")) or x.get("rc") == "TIMEOUT") or not isinstance(x.get("verdict"), str):
            ev.X.append(f"{t}: rc / verdict missing")
            continue
        if x["rc"] != 0 or x["verdict"] in ("CRASH", "NO RECORD"):   # a crashed / killed rank: B6 unless it reads as OOM
            (ev.I.append(f"Q5 OOM crash (reads as OOM, not a pass, not a build verdict): rank {r}") if ooms(x.get("error")) else
             ev.B.append(f"B6 default-environment rank failure: Q5 rank {r} rc {x['rc']} {x['verdict']}: {str(x.get('error'))[:160]}"))
            continue
        if not need(ev, x, {"path": ("in", ("FAST", "FALLBACK")), "give_up": "list", "log": "list", "oom": "bool", "forwards": "list"}, t):
            continue
        d_oom = ooms(x.get("reason"), x.get("error"), *x["log"])
        agree(ev, t, "verdict", x["verdict"], "OK" if x["path"] == "FAST" and not x["give_up"] else "NOT FAST")
        agree(ev, t, "oom", x["oom"], d_oom)
        build_fail = bool(x["give_up"]) or any(k in str(v) for v in x["log"] for k in ("extension build", "build/load"))
        if build_fail and not d_oom:
            ev.B.append(f"B6 default-environment build failure: {t}: {str(x['give_up'] or x.get('reason'))[:160]}")
            continue
        if x["path"] != "FAST" or build_fail:
            (ev.I.append(f"Q5 OOM fallback (reads as OOM, not a pass): rank {r}") if d_oom else
             ev.I.append(f"Q5 not answered: rank {r} not fast without a build failure: {str(x.get('reason'))[:160]}"))
            continue
        if not need(ev, x, {"defines": ("eq", pair("SC6")), "build": ("eq", "SC6"), "natives_freed": "list", "module_seconds": "dict",
                            "t_hook_start": "num", "t_hook_end": "num", "libraries": "list", "memory_gib": "dict"}, t):
            continue
        agree(ev, t, "natives_freed", sorted(x["natives_freed"]), NATIVES)
        if x["t_hook_start"] < rec["t_go"]:
            ev.X.append(f"{t}: hook started before the race barrier opened")
        fw, fm = keyed(ev, x["forwards"], lambda f: f["T"], Q5_FWD_T, f"{t} forwards")
        if fm or not all(need(ev, f, {"nonfinite": "int0", "shape": ("eq", [T, 4096])}, f"{t} forward T{T}") for T, f in fw.items()):
            ev.X.append(f"{t}: FAST without its 4 valid forwards")
            continue
        if any(f["nonfinite"] for f in fw.values()):
            ev.B.append(f"B2 nonfinite: {t} forwards {[T for T, f in fw.items() if f['nonfinite']]}")
            continue
        fast += 1
    # the producer's derived lists, re-derived with ITS formulas (q5_parent_finalize)
    xs = [ranks[r] for r in sorted(ranks)]
    agree(ev, w, "build_failure_ranks", sorted(rec["build_failure_ranks"]), [x["rank"] for x in xs if x.get("give_up") or x.get("rc") != 0 or any(
        "extension build" in str(ln) or "build/load" in str(ln) for ln in (x.get("log") or []))])
    agree(ev, w, "oom_ranks", sorted(rec["oom_ranks"]), [x["rank"] for x in xs if x.get("oom") or ooms(x.get("error"), x.get("reason"))])
    agree(ev, w, "verdict", rec["verdict"], "PASS" if fast == 8 and not miss and not rec["build_failure_ranks"] else "FAIL")
    libs = sorted({lib for x in ranks.values() for lib in (x.get("libraries") or []) if lib})
    agree(ev, w, "libraries", sorted(rec["libraries"]), libs)
    agree(ev, w, "libraries_under_build_root", rec["libraries_under_build_root"], bool(libs) and all(l.startswith(rec["build_root"]) for l in libs))
    agree(ev, w, "builds_selected", sorted(rec["builds_selected"]), sorted({str(x.get("build")) for x in ranks.values()}))
    if not rec["libraries_under_build_root"]:
        ev.R.append(f"Q5: libraries not all under the default build root {rec['build_root']}: {libs}")
    mem, gate = rec["memory"], rec["memory_gate"]
    ok_mem = need(ev, mem, {"samples": "int0", "peak_used_gib": "num", "used_before_gib": "num", "total_gib": "num"}, "Q5 memory") and \
        need(ev, gate, {"free_gib": "num", "need_gib": "num"}, "Q5 memory gate")
    if ok_mem and (mem["samples"] < 1 or mem["peak_used_gib"] < mem["used_before_gib"]):
        ev.I.append(f"Q5: no measured 8-rank memory peak (samples {mem['samples']})")
    elif ok_mem:
        ev.R.append(f"Q5 MEASURED memory: peak {mem['peak_used_gib']} GiB of {mem['total_gib']} GiB ({mem['samples']} NVML samples, 250 ms; "
                    f"before the race {mem['used_before_gib']} GiB); 80 GB-card headroom {round(74.5 - mem['peak_used_gib'], 1)} GiB")
    if ok_mem and gate["free_gib"] < gate["need_gib"]:
        ev.X.append("Q5: ranks ran although the memory gate's free memory was below its need")
    if sorted(rec["ready_ranks"]) != RANKS and fast == 8:
        ev.X.append(f"Q5: 8 fast ranks but only {rec['ready_ranks']} reached the race barrier")


def check_stockwarm(ev: Ev, rec) -> None:
    if not need(ev, rec, {"calls": "list", "prepare_s": "num", "verdict": ("eq", "REPORT")}, "stockwarm"):
        return
    calls, miss = keyed(ev, rec["calls"], lambda c: c["T"], STOCKWARM_T, "stockwarm calls")
    if miss:
        ev.I.append(f"stockwarm: no first call at T {miss}")
    for T, c in calls.items():
        if need(ev, c, {"first_s": "num0", "second_s": "num0", "nonfinite": "int0"}, f"stockwarm T{T}") and c["nonfinite"]:
            ev.R.append(f"STOCK NONFINITE (report only): stockwarm T{T}: {c['nonfinite']} elements")


# ------------------------------------------------------------------------------------------------ Q1
def gate_derived(g: dict):
    """(pass, part) re-derived from a recomputed gate's raw values with the sealed bounds (NaN fails closed, as in the
    module); None if a value is missing or not a number."""
    lab, R = g.get("label"), TYPES["real"]
    try:
        if lab == "empty":
            if not (isinstance(g["local_ids"], bool) and R(g["max_abs"])):
                return None
            return (not g["local_ids"] and g["max_abs"] == 0), "empty:0"
        if lab == "T<8 pooled":
            if not (R(g["batch"]) and is_int(g["rows"])):
                return None
            return g["batch"] < POOLED_TOL and g["rows"] == 28, f"T<8x{g['rows']}:{g['batch']:.1e}"
        nf, row = g["nonfinite"], g["row"]
        if not (is_int(nf) and R(row)):
            return None
        if lab.startswith("iso"):
            b, e = g["batch"], g["expert"]
            if not (R(b) and R(e)):
                return None
            return (nf == 0 and b < BATCH_TOL and row < ROW_TOL and e < EXPERT_TOL), f"{lab}:{b:.1e}/r{row:.1e}/e{e:.1e}"
        t = int(lab[1:])
        if t < 8:
            return nf == 0 and row < ROW_TOL, f"T{t}:r{row:.1e}"
        if not R(g["batch"]) or (t == 128 and not is_int(g["touched_local_experts"])):
            return None
        ok = nf == 0 and g["batch"] < BATCH_TOL and row < ROW_TOL and (t != 128 or g["touched_local_experts"] == 32)
        return ok, f"T{t}:{g['batch']:.1e}/r{row:.1e}"
    except (KeyError, TypeError, ValueError):
        return None


def check_replay(ev: Ev, rp, where: str):
    """{label: derived pass} after checking every gate, its summary part and both summary strings; None if invalid."""
    if not need(ev, rp, {"gates": "list", "summary": "str", "summary_short": "str", "all_pass": "bool", "short_pass": "bool"}, where):
        return None
    gates, miss = keyed(ev, rp["gates"], lambda g: g["label"], FULL_LABELS, f"{where} gates")
    if miss:
        ev.X.append(f"{where}: recomputed gates missing {miss[:5]}")
        return None
    der = {}
    for lab, g in gates.items():
        d = gate_derived(g)
        if d is None:
            ev.X.append(f"{where} {lab}: gate values missing or not numbers")
            return None
        if not agree(ev, f"{where} {lab}", "pass", g.get("pass"), d[0]) or not agree(ev, f"{where} {lab}", "part", g.get("part"), d[1]):
            return None
        der[lab] = d[0]
    ok = agree(ev, where, "summary", rp["summary"], " ".join(gates[l]["part"] for l in FULL_LABELS))
    ok &= agree(ev, where, "summary_short", rp["summary_short"], " ".join(gates[l]["part"] for l in SHORT_LABELS))
    ok &= agree(ev, where, "all_pass", rp["all_pass"], all(der.values()))
    ok &= agree(ev, where, "short_pass", rp["short_pass"], all(der[l] for l in SHORT_LABELS))
    if any(is_int(g.get("nonfinite")) and g["nonfinite"] for g in gates.values()):
        ev.B.append(f"B2 nonfinite: {where} recomputed gates")
    return der if ok else None


def check_q1_item(ev: Ev, L: int, r: int, it: dict, fwd_ok=True) -> None:
    t = f"Q1 L{L} r{r}"
    p = it.get("path")
    if p == "ERROR":
        ev.B.append(f"B1 crash{' (reads as OOM)' if ooms(it.get('error')) else ''}: {t} raised {str(it.get('error'))[:160]}")
        return
    if p in ("NO DATA", "NO TIME"):
        ev.I.append(f"{t}: {p}")
        return
    if p not in ("FAST", "FALLBACK"):
        ev.X.append(f"{t}: path {p!r}")
        return
    base = {"offset": ("eq", 32 * r), "path": ("in", ("FAST", "FALLBACK")), "norm": "dict", "scale_bytes": "dict", "bytes_prmt_exact": "bool",
            "bytes_sc6_ok": "bool", "expected_build": "str", "scale_2": "dict", "guards": "dict", "own_key": "list", "seed_keys": "list",
            "history": "dict", "admission_expected": "str", "admission_mode": "str", "log": "list", "give_up": "list", "oom": "bool", "hook_s": "num"}
    if not need(ev, it, base, t):
        return
    sb = it["scale_bytes"]
    if not need(ev, sb, {"bytes": "int0", "below_0x40": "int0", "outside_prmt": "int0", "above_0x7f": "int0"}, f"{t} scale bytes") or sb["bytes"] == 0:
        return
    d_prmt, d_sc6 = sb["outside_prmt"] == 0, sb["below_0x40"] == 0 and sb["above_0x7f"] == 0
    build = "SC6" if d_prmt and d_sc6 else ("PRMT" if d_prmt else "LUT")
    ok = agree(ev, t, "bytes_prmt_exact", it["bytes_prmt_exact"], d_prmt) & agree(ev, t, "bytes_sc6_ok", it["bytes_sc6_ok"], d_sc6)
    ok &= agree(ev, t, "expected_build", it["expected_build"], build)
    key = it["own_key"]
    ok &= agree(ev, t, "own_key[1:]", key[1:] if len(key) == 3 else None, pair(build))
    if not need(ev, it["history"], {"sampled_lower": "list", "complete": "bool"}, f"{t} history"):
        return
    agree(ev, t, "history.complete", it["history"]["complete"], all(l in it["history"]["sampled_lower"] for l in range(1, L)))
    expected = "full" if L == Q1_FIRST or key not in it["seed_keys"] else "short"
    ok &= agree(ev, t, "admission_expected", it["admission_expected"], expected)
    text = [it.get("reason"), it.get("error")] + it["log"] + it["give_up"]
    ok &= agree(ev, t, "oom", it["oom"], ooms(*text))
    if not ok:
        return
    if p == "FALLBACK":
        why = str(it.get("reason"))
        if not agree(ev, t, "admission_mode", it["admission_mode"], expected):
            return
        rp = check_replay(ev, it["replay"], f"{t} rebuilt recomputation") if "replay" in it else None
        if "replay" in it and (rp is None or not agree(ev, t, "forced_full_pass", it.get("forced_full_pass"), all(rp.values()))):
            return
        if it["oom"]:
            ev.B.append(f"B3 fallback ON CUDA OOM (reads as OOM, not a weight refusal; serving would run this layer on stock too): {t}")
        elif "self-test" not in why or it["give_up"]:
            ev.B.append(f"B3 fallback ({it['admission_expected']} admission): {t}: {why[:180]}")
        elif rp is None:
            (ev.B.append(f"B3 fallback ({expected} sweep, certain): {t}: {why[:160]}") if expected == "short" or L == Q1_FIRST or it["history"]["complete"]
             else ev.I.append(f"{t}: full-sweep fallback, history unknown and no recomputation: cannot tell what serving would do"))
        else:
            short_ok, full_ok = all(rp[l] for l in SHORT_LABELS), all(rp.values())
            if (expected == "short" and short_ok) or (expected == "full" and full_ok):
                ev.X.append(f"{t}: the module fell back but the recomputed {expected} sweep passes")
            elif expected == "short" or not short_ok or L == Q1_FIRST or it["history"]["complete"]:
                ev.B.append(f"B3 fallback ({expected} sweep, certain in serving): {t}: {why[:160]}")
            else:
                fails = [l for l in FULL_LABELS if not rp[l]]
                ev.R.append(f"Q1 CONDITIONAL fallback (report only, for T3): {t} fails only full-sweep gates {fails}; serving runs that sweep "
                            f"here only if no unsampled earlier layer (of 2..{L - 1}) cached build {build}")
        return
    if not need(ev, it, {"defines": ("eq", pair(build)), "build": ("eq", build), "selftest_logged": "str", "natives_freed": "list",
                         "module_seconds": "dict", "replay": "dict", "replay_matches_module_log": "bool", "forced_full_pass": "bool",
                         "forwards": "list"}, t):
        return
    if build == "LUT":
        ev.B.append(f"B4 LUT: {t} selected the LUT build")
    elif build == "PRMT":
        ev.R.append(f"{t}: plain PRMT build (not SC6): an extra cold build at startup")
    ok = agree(ev, t, "natives_freed", sorted(it["natives_freed"]), NATIVES)
    ok &= agree(ev, t, "guards", it["guards"], {"check_layer": None, "serving_mode": None, "use_marlin": True})
    ok &= agree(ev, t, "norm exact", (it["norm"].get("kernel_norm_weight_ok"), it["norm"].get("inexact_elements"), it["norm"].get("eps_ok")), (True, 0, True))
    mode = "full" if "T<" in it["selftest_logged"] else "short"
    ok &= agree(ev, t, "admission_mode", it["admission_mode"], mode) & agree(ev, t, "module sweep vs expected", mode, expected)
    rp = check_replay(ev, it["replay"], f"{t} recomputation")
    if rp is None or not ok:
        return
    logged = it["replay"]["summary"] if mode == "full" else it["replay"]["summary_short"]
    agree(ev, t, "replay_matches_module_log", it["replay_matches_module_log"], logged == it["selftest_logged"])
    agree(ev, t, "forced_full_pass", it["forced_full_pass"], all(rp.values()))
    if logged != it["selftest_logged"]:
        ev.X.append(f"{t}: the module's logged self-test string differs from the recomputation")
    serving = FULL_LABELS if mode == "full" else SHORT_LABELS
    if not all(rp[l] for l in serving):
        ev.X.append(f"{t}: admitted ({mode} sweep) but the recomputed serving gates fail: contradictory")
    elif not all(rp.values()):
        g = {x["label"]: x for x in it["replay"]["gates"]}
        f = [l for l in FULL_LABELS if not rp[l]]
        ev.R.append(f"Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): {t} gates {f} "
                    f"({'; '.join(l + ' ' + fmt(g[l].get('batch') if 'pooled' in l else g[l].get('row')) for l in f[:3])})")
    fw, fm = keyed(ev, it["forwards"], lambda f: f["T"], Q1_FWD_T, f"{t} forwards")
    if fm or not all(need(ev, f, {"nonfinite": "int0", "shape": ("eq", [T, 4096])}, f"{t} forward T{T}") for T, f in fw.items()):
        ev.X.append(f"{t}: FAST without its 3 valid forwards")
    elif any(f["nonfinite"] for f in fw.values()):
        ev.B.append(f"B2 nonfinite: {t} forwards")


def check_q1(ev: Ev, rec) -> None:
    if not need(ev, rec, {"items": "list", "verdict": "str", "layers": ("eq", list(Q1_LAYERS)), "full_sizes": ("eq", list(FULL_T)),
                          "layer_sizes": ("eq", list(SHORT_T)), "isolation_sizes": ("eq", list(ISO_T)), "arm_a": ("eq", list(ARM_A["default"])),
                          "module_gates": ("eq", {"_SELFTEST_TOL": BATCH_TOL, "_ROW_TOL": ROW_TOL, "_EXPERT_TOL": EXPERT_TOL,
                                                  "_POOLED_SMALL_TOL": POOLED_TOL, "_SMALL_T_ROWS": 8})}, "Q1"):
        return   # the module's own sweep sizes and bounds must be the sealed ones this validator re-derives against
    items, miss = keyed(ev, rec["items"], lambda i: (i["layer"], i["rank"]), [(L, r) for L in Q1_LAYERS for r in RANKS], "Q1 items")
    for k in miss:
        ev.I.append(f"Q1 L{k[0]} r{k[1]}: no record")
    for r in RANKS:   # serving order: the seed each item ran with is re-derived from this rank's EARLIER sampled items
        keys, processed = [], []
        for L in Q1_LAYERS:
            it = items.get((L, r))
            if it is None:
                continue
            if it.get("path") in ("FAST", "FALLBACK"):
                hist = it.get("history") if isinstance(it.get("history"), dict) else {}
                agree(ev, f"Q1 L{L} r{r}", "seed_keys", it.get("seed_keys"), keys)
                agree(ev, f"Q1 L{L} r{r}", "history.sampled_lower", hist.get("sampled_lower"), processed)
                check_q1_item(ev, L, r, it)
                if it["path"] == "FAST" and isinstance(it.get("own_key"), list) and it["own_key"] not in keys:
                    keys = keys + [it["own_key"]]
            else:
                check_q1_item(ev, L, r, it)
            if it.get("path") in ("FAST", "FALLBACK", "ERROR"):
                processed = processed + [L]
    agree(ev, "Q1", "verdict", rec["verdict"], "COMPLETE" if not miss and all(i.get("path") in ("FAST", "FALLBACK") for i in items.values()) else "INCOMPLETE")


# ------------------------------------------------------------------------------------------------ Q3
STOCK_REL = ("vs_marlin", "row_vs_marlin", "max_abs_vs_marlin")


def check_case(ev: Ev, c, where: str, kind: str) -> bool:
    """kind: std (per-rank width case), iso, sum. Stock-relative metrics may be NaN only where stock output was nonfinite."""
    name = c.get("case") if isinstance(c, dict) else None
    spec = {"case": "str", "family": ("in", ("R", "E")), "T": "int", "cls": ("eq", kind), "nonfinite": "dict", "stock_aa": "dict",
            "vs_marlin": "numnan", "row_vs_marlin": "numnan", "max_abs_vs_marlin": "numnan", "marlin_bit_equal": "p01", "gap_over_aa": "dict"}
    if kind == "std":
        spec.update(local_routes="int0", tokens_routed="int0")
    if kind == "sum":
        spec.update(ranks=("eq", RANKS), layer="int")
    oracle = kind == "iso" or (str(name)[:1] == "R" and c.get("T") in ORACLE_T)
    if oracle:
        spec.update(vs_oracle="numnan", row_vs_oracle="numnan", oracle_vs_marlin="numnan", row_oracle_vs_marlin="numnan")
    if kind == "iso":
        spec.update(expert_vs_marlin="numnan")
    if not need(ev, c, spec, where) or not need(ev, c["nonfinite"], {"m0d": "int0", "stock_a1": "int0", "stock_a2": "int0", "stock_b": "int0"}, f"{where} nonfinite"):
        return False
    aa = c["stock_aa"]
    if not need(ev, aa, {"batch": "numnan", "row": "numnan", "bit": "p01"} | ({"expert": "numnan"} if kind == "iso" else {}), f"{where} stock A/A"):
        return False
    want_T = int(name[3:-1]) if kind == "iso" else int(name[1:])
    if c["T"] != want_T:
        ev.X.append(f"{where}: T {c['T']} != {want_T}")
        return False
    if kind == "std" and not (c["tokens_routed"] <= c["T"] and c["tokens_routed"] <= c["local_routes"] <= 8 * c["T"]):
        ev.X.append(f"{where}: route counts impossible ({c['local_routes']} local routes, {c['tokens_routed']} routed tokens, T {c['T']})")
        return False
    if kind == "std" and c["tokens_routed"] > 0 and not (is_num(c.get("marlin_bit_equal_routed_rows")) and is_num(aa.get("bit_routed_rows"))):
        ev.X.append(f"{where}: routed-row bit shares missing")
        return False
    nf = c["nonfinite"]
    stock_bad = nf["stock_a1"] or nf["stock_a2"] or nf["stock_b"]
    m0d_vals = [c[k] for k in ("vs_oracle", "row_vs_oracle") if k in c]
    stock_vals = [c[k] for k in STOCK_REL + ("oracle_vs_marlin", "row_oracle_vs_marlin", "expert_vs_marlin") if k in c] + \
        [aa[k] for k in ("batch", "row", "expert") if k in aa]
    if not nf["m0d"] and not all(is_num(v) for v in m0d_vals):
        ev.X.append(f"{where}: M0d metrics missing / not finite while M0d output is finite")
        return False
    if not stock_bad and not nf["m0d"] and not all(is_num(v) for v in stock_vals):
        ev.X.append(f"{where}: stock-relative metrics not finite while every output is finite")
        return False
    if nf["m0d"]:
        ev.B.append(f"B2 nonfinite: {where}: {nf['m0d']} M0d elements")
    if stock_bad:
        ev.R.append(f"STOCK NONFINITE (report only, not M0d): {where}: {dict(nf)}")
    return True


def check_q3(ev: Ev, rec) -> None:
    if not need(ev, rec, {"items": "list", "layer_sums": "list", "verdict": "str"}, "Q3"):
        return
    no_layer = {i.get("layer") for i in rec["items"] if isinstance(i, dict) and "rank" not in i}
    exp = [(L, r) for L in Q1_LAYERS for r in RANKS if L not in no_layer]
    items, miss = keyed(ev, [i for i in rec["items"] if isinstance(i, dict) and "rank" in i], lambda i: (i["layer"], i["rank"]), exp, "Q3 items")
    unmeasured = len(miss) + 8 * len(no_layer)
    full_layers = []
    for L in Q1_LAYERS:
        good = 0
        for r in RANKS:
            it = items.get((L, r))
            t = f"Q3 L{L} r{r}"
            if it is None:
                continue
            s = it.get("status")
            if s == "ERROR":
                ev.B.append(f"B1 crash{' (reads as OOM)' if ooms(it.get('error')) else ''}: {t} raised {str(it.get('error'))[:160]}")
            elif s == "FALLBACK":
                ev.B.append(f"B3 fallback{' ON CUDA OOM (reads as OOM)' if ooms(it.get('prepare_log')) else ''} (later-layer sweep): {t}")
            elif s in ("NO DATA", "NO TIME"):
                unmeasured += 1
            elif s != "FAST":
                ev.X.append(f"{t}: status {s!r}")
            elif need(ev, it, {"offset": ("eq", 32 * r), "build": ("in", ("SC6", "PRMT", "LUT")), "cases": "list", "oom": ("eq", False),
                               "defines": "list"}, t) and agree(ev, t, "defines (frozen M0d tuples)", it["defines"], pair(it["build"])):
                if it["build"] == "LUT":
                    ev.B.append(f"B4 LUT: {t}")
                cases, cm = keyed(ev, it["cases"], lambda c: c["case"], Q3_CASES, f"{t} cases")
                if cm:
                    ev.X.append(f"{t}: FAST with {len(cm)} of {len(Q3_CASES)} cases missing")
                elif all(check_case(ev, c, f"{t} {k}", "iso" if k.startswith("iso") else "std") for k, c in cases.items()):
                    good += 1
        if good == 8:
            full_layers.append(L)
    sums = [c for c in rec["layer_sums"] if isinstance(c, dict)]
    for L in full_layers:
        got, sm = keyed(ev, [c for c in sums if c.get("layer") == L], lambda c: c["case"], Q3_CASES[:-2], f"Q3 L{L} eight-rank sums")
        if sm:
            ev.X.append(f"Q3 L{L}: 8 ranks measured but {len(sm)} of 44 eight-rank sums absent")
        for k, c in got.items():
            check_case(ev, c, f"Q3 L{L} sum {k}", "sum")
    stray = sorted({str(c.get("layer")) for c in sums if c.get("layer") not in full_layers})
    if stray:
        ev.X.append(f"Q3: eight-rank sums for layers without 8 valid ranks: {stray}")
    if unmeasured:
        ev.I.append(f"Q3: {unmeasured} of 32 (layer, rank) items not measured")
    agree(ev, "Q3", "verdict", rec["verdict"], "COMPLETE" if len(items) == 32 and all(i.get("status") == "FAST" for i in items.values()) and not no_layer else "INCOMPLETE")


# ------------------------------------------------------------------------------------------------ Q2
HDR = {"gate_up_proj": ("U8", [256, 8192, 2048]), "gate_up_proj_weight_scale": ("F8_E4M3", [256, 8192, 256]),
       "gate_up_proj_weight_scale_2": ("F32", [256, 2]), "down_proj": ("U8", [256, 4096, 2048]), "down_proj_weight_scale": ("F8_E4M3", [256, 4096, 256]),
       "down_proj_weight_scale_2": ("F32", [256]), "gate_up_proj_input_scale": ("F32", [256, 2]), "down_proj_input_scale": ("F32", [256]),
       "post_expert_norm.weight": ("BF16", [4096])}


def check_q2(ev: Ev, rec, tm, cfg) -> None:
    eps = (cfg or {}).get("text_config", cfg or {}).get("post_norm_eps")
    if not is_num(eps):
        ev.X.append("Q2: the pinned official config.json is unreadable here")
    elif float(eps) != POST_NORM_EPS:
        ev.B.append("B3 certain fallback: the official config's post_norm_eps != the kernel's 1e-8")
    if not need(ev, rec, {"layers": "list", "guard_failures": "list", "header_failures": "list", "lut_layers": "list",
                          "prmt_not_sc6_layers": "list", "measured_layers": "int0", "verdict": "str"}, "Q2") or tm is None:
        if tm is None:
            ev.X.append("Q2: the pinned tensor map is unreadable here")
        return
    layers, miss = keyed(ev, rec["layers"], lambda x: x["layer"], list(range(1, 61)), "Q2 layers")
    if miss:
        ev.X.append(f"Q2: {len(miss)} of 60 layer records absent")
    guard, hdrf, lut, prmt, nodata, unc = [], [], [], [], [], 0
    for L, x in sorted(layers.items()):
        t = f"Q2 layer {L}"
        if not need(ev, x, {"header_ok": "bool", "excluded": "list", "status": ("in", ("MEASURED", "NO DATA"))}, t):
            continue
        d_hdr = all(tm.get(f"model.language_model.layers.{L}.mlp.experts.{s}", {}).get("dtype") == dt and
                    tm.get(f"model.language_model.layers.{L}.mlp.experts.{s}", {}).get("shape") == sh for s, (dt, sh) in HDR.items())
        agree(ev, t, "header_ok", x["header_ok"], d_hdr)
        if not d_hdr or x["excluded"] != [False, False]:
            hdrf.append(L)
            ev.B.append(f"B3 certain fallback: {t}: header / exclusion does not match the fast path's contract")
        if x["status"] != "MEASURED":
            nodata.append(L)
            continue
        if not need(ev, x, {"norm": "dict", "ranks": "list", "scale_bytes": "list", "guards_pass_all_ranks": "bool", "sampled_experts": "int0",
                            "any_outside_prmt": "bool", "any_below_sc6": "bool"}, t):
            continue
        rk, rm = keyed(ev, x["ranks"], lambda y: y["rank"], RANKS, f"{t} guards")
        if rm or not all(need(ev, y, {"refusal": "nstr"}, f"{t} rank {r} guard") for r, y in rk.items()):
            ev.X.append(f"{t}: guard outcomes missing")
            continue
        refused = {r: y["refusal"] for r, y in rk.items() if y["refusal"] is not None}
        for r, why in refused.items():
            ev.B.append(f"B3 certain fallback: {t} rank {r} guard refusal: {why[:140]}")
        if refused:
            guard.append(L)
        agree(ev, t, "guards_pass_all_ranks", x["guards_pass_all_ranks"], not refused)
        n = x["norm"]
        if need(ev, n, {"kernel_norm_weight_ok": "bool", "inexact_elements": "int0"}, f"{t} norm"):
            agree(ev, t, "kernel_norm_weight_ok", n["kernel_norm_weight_ok"], n["inexact_elements"] == 0)
            if not n["kernel_norm_weight_ok"] and len(refused) != 8:
                ev.X.append(f"{t}: an inexact norm gain must refuse every rank")
        sb, sm = keyed(ev, x["scale_bytes"], lambda y: y["rank"], RANKS, f"{t} scale bytes")
        if sm:
            continue
        d_out = d_below = False
        for r, y in sb.items():
            if not need(ev, y, {"source": "str", "experts": "int0"}, f"{t} rank {r} scale bytes"):
                continue
            if y["experts"] == 0:
                unc += 1
                continue
            if need(ev, y, {"bytes": "int0", "below_0x40": "int0", "outside_prmt": "int0", "above_0x7f": "int0", "prmt": "bool", "sc6": "bool"}, f"{t} rank {r} scale bytes"):
                agree(ev, f"{t} rank {r}", "prmt", y["prmt"], y["outside_prmt"] == 0)
                agree(ev, f"{t} rank {r}", "sc6", y["sc6"], y["outside_prmt"] == 0 and y["below_0x40"] == 0 and y["above_0x7f"] == 0)
                d_out |= y["outside_prmt"] > 0
                d_below |= y["below_0x40"] > 0
        agree(ev, t, "sampled_experts", x["sampled_experts"], sum(y.get("experts", 0) for y in sb.values()))
        agree(ev, t, "any_outside_prmt", x["any_outside_prmt"], d_out)
        agree(ev, t, "any_below_sc6", x["any_below_sc6"], d_below)
        if d_out:
            lut.append(L)
            ev.B.append(f"B4 LUT: {t}: a scale byte outside 0x08..0x7E (that rank-layer selects the LUT build)")
        elif d_below:
            prmt.append(L)
            ev.R.append(f"{t}: a scale byte below 0x40: plain PRMT build there (extra cold build)")
    agree(ev, "Q2", "guard_failures", sorted(g.get("layer") for g in rec["guard_failures"] if isinstance(g, dict)), guard)
    agree(ev, "Q2", "header_failures", sorted(rec["header_failures"]), hdrf)
    agree(ev, "Q2", "lut_layers", sorted(rec["lut_layers"]), lut)
    agree(ev, "Q2", "prmt_not_sc6_layers", sorted(rec["prmt_not_sc6_layers"]), prmt)
    meas = len(layers) - len(nodata)
    agree(ev, "Q2", "measured_layers", rec["measured_layers"], meas)
    agree(ev, "Q2", "verdict", rec["verdict"], "COMPLETE" if meas == 60 else "INCOMPLETE")
    if nodata:
        ev.I.append(f"Q2: {len(nodata)} of 60 layers without their small tensors")
    if unc:
        ev.R.append(f"Q2 UNCOVERED: {unc} (layer, rank) pairs without any scale-byte sample")


# ------------------------------------------------------------------------------------------------ Q4
def le(x, bound) -> bool:
    """Fail-closed x <= bound (NaN / inf never pass), as m0_box.finite_le."""
    return is_num(x) and x <= bound


def q4_case_fail(c: dict) -> list:
    aa, why = c["stock_aa"], []
    if c["nonfinite"] or not c["oracle_finite"]:
        why.append(f"nonfinite {c['nonfinite']}, oracle finite {c['oracle_finite']}")
    if not (le(c["indep_bit_equal"], 1.0) and c["indep_bit_equal"] == 1.0):
        why.append(f"independent reference != module oracle ({c['indep_bit_equal']})")
    if not (le(c["vs_oracle"], BATCH_TOL) and le(c["row_vs_oracle"], ROW_TOL)):
        why.append(f"vs oracle {fmt(c['vs_oracle'])} / row {fmt(c['row_vs_oracle'])}")
    if not aa["finite"]:
        why.append("the stock A/A arm is not finite")
        return why
    if not (le(c["vs_marlin"], max(STOCK_FLOOR_B, AA_MULT * aa["batch"])) and le(c["row_vs_marlin"], max(STOCK_FLOOR_R, AA_MULT * aa["row"]))):
        why.append(f"vs stock {fmt(c['vs_marlin'])} / row {fmt(c['row_vs_marlin'])}")
    if not (is_num(c["marlin_bit_equal"]) and aa["bit"] - BIT_MARGIN <= c["marlin_bit_equal"] <= 1.0):
        why.append(f"bit share {fmt(c['marlin_bit_equal'], '.4f')} < A/A {fmt(aa['bit'], '.4f')} - {BIT_MARGIN}")
    return why


def check_q4(ev: Ev, rec) -> None:
    if not need(ev, rec, {"cases": "list", "prepares": "list", "soak": "list", "soak_prepares": "list", "numerics_verdict": "str",
                          "soak_verdict": "str", "soak_complete": "bool", "verdict": "str", "expected_inventory": "list"}, "Q4"):
        return
    inv = [(cfg, k, lo, f"{n}{t}") for k, lo, cfg in Q4_PLAN for n in (("T", "uni") if (k, cfg) in Q4_UNI else ("T",)) for t in Q4_T]
    cases, miss = keyed(ev, rec["cases"], lambda c: (c["config"], c["kind"], c["lo"], c["case"]), inv, "Q4 cases")
    fail = 0
    spec = {"variant": ("eq", "m0d"), "class": ("eq", "std"), "stock": ("eq", "marlin"), "indep_semantics": ("eq", "stock-scale"), "T": "int",
            "nonfinite": "int0", "oracle_finite": "bool", "vs_oracle": "real", "row_vs_oracle": "real", "indep_bit_equal": "real", "vs_marlin": "real",
            "row_vs_marlin": "real", "marlin_bit_equal": "real", "stock_aa": "dict", "stock_bounds": "dict"}
    for k, c in cases.items():
        t = f"Q4 {k}"
        if not need(ev, c, spec, t) or not need(ev, c["stock_aa"], {"batch": "real", "row": "real", "bit": "real", "finite": "bool"}, f"{t} stock A/A"):
            continue
        aa = c["stock_aa"]
        agree(ev, t, "T", c["T"], int(k[3].lstrip("Tuni")))
        if aa["finite"] and is_num(aa["batch"]) and is_num(aa["row"]):
            agree(ev, t, "stock_bounds", c["stock_bounds"], {"batch": max(STOCK_FLOOR_B, AA_MULT * aa["batch"]),
                                                              "row": max(STOCK_FLOOR_R, AA_MULT * aa["row"]), "bit": aa["bit"] - BIT_MARGIN})
        why = q4_case_fail(c)
        if why:
            fail += 1
            ev.B.append(f"{'B2 nonfinite' if c['nonfinite'] else 'B5 Q4 numerics'}: {t}: {'; '.join(why)}")
    for cfg in ARM_A:
        v = [c.get("vs_marlin") for k, c in cases.items() if k[0] == cfg]
        if v and not (all(is_num(x) for x in v) and statistics.median(v) <= MEDIAN_MAX):
            fail += 1
            ev.B.append(f"B5 Q4 numerics: {cfg} median vs stock not <= {MEDIAN_MAX} (or a NaN case)")
    preps, pm = keyed(ev, rec["prepares"], lambda p: (p["kind"], p["config"]), [(f"{k}@{lo}", cfg) for k, lo, cfg in Q4_PLAN], "Q4 prepares")
    sprep, spm = keyed(ev, rec["soak_prepares"], lambda p: (p["kind"], p["config"]), [("board@96", c) for c in ARM_A], "Q4 soak prepares")
    for (kind, cfg), p_, soakp in [(k, v, False) for k, v in preps.items()] + [(k, v, True) for k, v in sprep.items()]:
        t = f"Q4 {'soak ' if soakp else ''}prepare {kind} {cfg}"
        if not need(ev, p_, {"variant": ("eq", "m0d"), "path_ok": "bool"}, t):
            continue
        if "defines" not in p_:
            fail += not soakp
            ev.B.append(f"B5 Q4 path gate: {t}: {str(p_.get('path'))[:120]}")
            continue
        if not need(ev, p_, {"prmt": "bool", "sc6": "bool", "defines": "list"}, t):
            continue
        build = "SC6" if p_["sc6"] else ("PRMT" if p_["prmt"] else "LUT")
        agree(ev, t, "path_ok", p_["path_ok"], p_["defines"] == pair(build, cfg))
        if not p_["path_ok"] or build != "SC6":
            fail += not soakp
            ev.B.append(f"{'B4 LUT' if build == 'LUT' else 'B5 Q4 path gate'}: {t}: build {build}, defines {str(p_['defines'])[:120]}")
    gated = [r for r in rec["soak"] if isinstance(r, dict) and r.get("error") == "path gate" and "T" not in r]
    for r in gated:   # the producer's record for a soak arm whose prepare failed its path gate (already a B5 above)
        if r.get("pass") is not False or (r.get("config"), ) not in [(k[1],) for k, p_ in sprep.items() if not p_.get("path_ok")]:
            ev.X.append(f"Q4 soak: a path-gate record without a failed soak prepare: {r}")
    soak, sm = keyed(ev, [r for r in rec["soak"] if r not in gated], lambda r: (r["config"], r["T"]), [(c, t) for c in ARM_A for t in Q4_T], "Q4 soak runs")
    sspec = {"N": "int0", "K": "int0", "synced": "int0", "fail": "int0", "nonfinite": "int0", "queued_bits_differ": "int0", "synced_bits_differ": "int0",
             "synced_fail": "list", "oracles_finite": "bool", "max_vs_synced": "real", "max_vs_oracle": "real", "synced_vs_oracle_max": "real",
             "synced_spread_max": "real", "bit_equal_vs_synced_min": "real", "pass": "bool"}
    for k, r in soak.items():
        t = f"Q4 soak {k}"
        if not need(ev, r, sspec, t):
            continue
        why = []
        if not (r["N"] >= SOAK_N and r["K"] == SOAK_K and r["synced"] == SOAK_SYNCED):
            why.append(f"inventory N {r['N']} K {r['K']} synced {r['synced']}")
        if r["nonfinite"] or r["fail"] or r["synced_fail"] or not r["oracles_finite"]:
            why.append(f"fail {r['fail']}, synced fail {len(r['synced_fail'])}, nonfinite {r['nonfinite']}, oracles finite {r['oracles_finite']}")
        if r["queued_bits_differ"] or r["synced_bits_differ"] or r["bit_equal_vs_synced_min"] != 1.0:
            why.append(f"NOT BIT-EXACT: queued {r['queued_bits_differ']}, synced {r['synced_bits_differ']}")
        if not (le(r["max_vs_synced"], SOAK_SYNCED_MAX) and le(r["max_vs_oracle"], SOAK_ORACLE_MAX) and le(r["synced_vs_oracle_max"], BATCH_TOL)
                and le(r["synced_spread_max"], SOAK_SYNCED_MAX)):
            why.append(f"bounds: vs synced {fmt(r['max_vs_synced'])}, vs oracle {fmt(r['max_vs_oracle'])}, synced vs oracle "
                       f"{fmt(r['synced_vs_oracle_max'])}, synced spread {fmt(r['synced_spread_max'])}")
        agree(ev, t, "pass", r["pass"], not why)
        if why:
            ev.B.append(f"{'B2 nonfinite' if r['nonfinite'] else 'B5 Q4 soak'} {k}: {'; '.join(why)}")
    if miss or (sm and not gated):
        ev.I.append(f"Q4: {len(miss)} of {len(inv)} cases and {len(sm)} of 28 soak runs absent")
    agree(ev, "Q4", "expected_inventory size", len(rec["expected_inventory"]), len(inv))
    agree(ev, "Q4", "soak_complete", rec["soak_complete"], not sm and all(r.get("N", 0) >= SOAK_N for r in soak.values()))
    agree(ev, "Q4", "soak_verdict", rec["soak_verdict"], "PASS" if rec["soak"] and all(r.get("pass") for r in rec["soak"]) else "FAIL")
    if not miss and not pm:
        agree(ev, "Q4", "numerics_verdict", rec["numerics_verdict"], "PASS" if not fail else "FAIL")
    full = not miss and not sm
    agree(ev, "Q4", "verdict", rec["verdict"], ("PASS" if rec["numerics_verdict"] == "PASS" and rec["soak_verdict"] == "PASS" else "FAIL")
          + ("" if full else " (INCOMPLETE)"))


# ------------------------------------------------------------------------------------------------ fetch, cleanup
def check_fetch(ev: Ev, root: Path) -> dict:
    try:
        st = json.loads((root / "fetch/fetch_state.json").read_text())
    except Exception:  # noqa: BLE001
        st = None
    try:
        ab = json.loads((root / "fetch/FETCH_ABORT.json").read_text())
    except Exception:  # noqa: BLE001
        ab = None
    if st is None:
        if ab:
            ev.T3.append(f"fetch aborted ({ab.get('kind')}): {ab.get('error')}")
        else:
            ev.X.append("fetch: no fetch receipt (fetch_state.json)")
        return {}
    abort = st.get("abort") or ab
    if abort:
        (ev.T3 if abort.get("kind") in ("pin_mismatch", "missing_content_address", "fatal_http", "budget", "refused") else ev.I).append(
            f"fetch aborted ({abort.get('kind')}): {abort.get('error')}")
    try:
        plan = json.loads((MAN / "fetch_plan.json").read_text())
    except Exception:  # noqa: BLE001
        plan = {}
    if need(ev, st, {"status": "str", "items_total": ("eq", len(plan.get("items", []))), "cap_bytes": ("eq", plan.get("cap_bytes")),
                     "mirror": ("eq", plan.get("mirror")), "bytes_used": "int0"}, "fetch receipt") and st["bytes_used"] > st["cap_bytes"]:
        ev.T3.append(f"fetch: {st['bytes_used']} B read > cap {st['cap_bytes']} B")
    return st


def check_cleanup(ev: Ev, root: Path) -> None:
    try:
        c = json.loads((root / "cleanup_receipt.json").read_text())
    except Exception:  # noqa: BLE001
        c = None
    if not isinstance(c, dict) or c.get("verified") is not True:
        ev.R.append(f"CLEANUP NOT VERIFIED (operator: check the container and the weight scratch on the VM): {c}")
    else:
        ev.R.append(f"cleanup verified by the daemon: container absent {c.get('container_absent')}, scratch absent {c.get('scratch_absent')}")


# ------------------------------------------------------------------------------------------------ the numbers (report only)
def worst(vals):
    v = [x for x in vals if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return max(v, key=lambda x: (x != x, x)) if v else None


def tables(states: dict) -> list:
    """Compact per-question numbers for T3, read from the raw records (MEASURED on the box; nothing here is a verdict)."""
    rec = {k: (v.get("record") if v.get("state") == "OK" else None) for k, v in states.items()}
    L = []
    try:
        q5 = rec["q5build"]
        if isinstance(q5, dict) and isinstance(q5.get("ranks"), list):
            hw = [r.get("hook_wall_s") for r in q5["ranks"] if isinstance(r, dict)]
            L += ["## Q5 judge-default build, 8 racing ranks (MEASURED)", "",
                  f"- verdict {q5.get('verdict')}; builds {q5.get('builds_selected')}; hook wall per rank min / max "
                  f"{min([h for h in hw if is_num(h)], default=None)} / {worst(hw)} s; NVML peak {(q5.get('memory') or {}).get('peak_used_gib')} GiB; "
                  f"libraries under {q5.get('build_root')}: {q5.get('libraries_under_build_root')}", ""]
    except Exception as exc:  # noqa: BLE001
        L += [f"- Q5 numbers unavailable ({type(exc).__name__})", ""]
    try:
        q1 = rec["q1"]
        if isinstance(q1, dict):
            L += ["## Q1 real hook in serving's admission mode (MEASURED)", "", "| layer | FAST / FALLBACK / other | sweep | builds | worst serving-gate value / bound |",
                  "|---|---|---|---|---|"]
            for Lr in Q1_LAYERS:
                its = [i for i in q1.get("items", []) if isinstance(i, dict) and i.get("layer") == Lr]
                fast = [i for i in its if i.get("path") == "FAST"]
                ratio = []
                for i in fast:
                    labs = FULL_LABELS if i.get("admission_mode") == "full" else SHORT_LABELS
                    for g in (i.get("replay") or {}).get("gates", []):
                        if g.get("label") in labs and g.get("label") != "empty":
                            b = {"T<8 pooled": POOLED_TOL}.get(g["label"], ROW_TOL)
                            v = g.get("batch") if g["label"] == "T<8 pooled" else g.get("row")
                            ratio.append(v / b if is_num(v) else math.inf)
                L.append(f"| {Lr} | {len(fast)} / {sum(i.get('path') == 'FALLBACK' for i in its)} / {len(its) - len(fast) - sum(i.get('path') == 'FALLBACK' for i in its)} | "
                         f"{sorted({str(i.get('admission_mode')) for i in fast})} | {sorted({str(i.get('build')) for i in fast})} | {fmt(worst(ratio), '.2f')} |")
            L.append("")
    except Exception as exc:  # noqa: BLE001
        L += [f"- Q1 numbers unavailable ({type(exc).__name__})", ""]
    try:
        q3 = rec["q3"]
        if isinstance(q3, dict):
            L += ["## Q3 M0d vs stock vs stock A/A, eight-rank sums (MEASURED; a conditional proxy, report only)", "",
                  "| layer | worst vs stock (case) | its stock A/A | worst gap / A/A | worst row vs stock | worst vs oracle (R, iso) | min bit share |", "|---|---|---|---|---|---|---|"]
            for Lr in Q1_LAYERS:
                cs = [c for c in q3.get("layer_sums", []) if isinstance(c, dict) and c.get("layer") == Lr]
                if not cs:
                    L.append(f"| {Lr} | no eight-rank sums | | | | | |")
                    continue
                w = max(cs, key=lambda c: c["vs_marlin"] if is_num(c.get("vs_marlin")) else -1)
                gap = worst([(c.get("gap_over_aa") or {}).get("batch") for c in cs])
                L.append(f"| {Lr} | {fmt(w.get('vs_marlin'))} ({w.get('case')}) | {fmt((w.get('stock_aa') or {}).get('batch'))} | {fmt(gap, '.2f')} | "
                         f"{fmt(worst([c.get('row_vs_marlin') for c in cs]))} | {fmt(worst([c.get('vs_oracle') for c in cs]))} | "
                         f"{fmt(min([c['marlin_bit_equal'] for c in cs if is_num(c.get('marlin_bit_equal'))], default=None), '.4f')} |")
            L.append("")
    except Exception as exc:  # noqa: BLE001
        L += [f"- Q3 numbers unavailable ({type(exc).__name__})", ""]
    try:
        q2, q4 = rec["q2"], rec["q4"]
        if isinstance(q2, dict):
            L += ["## Q2 all 60 NVFP4 layers (MEASURED)", "", f"- measured {q2.get('measured_layers')}; guard failures "
                  f"{[g.get('layer') for g in q2.get('guard_failures', []) if isinstance(g, dict)]}; LUT {q2.get('lut_layers')}; plain PRMT "
                  f"{q2.get('prmt_not_sc6_layers')}; header {q2.get('header_failures')}", ""]
        if isinstance(q4, dict):
            cs = [c for c in q4.get("cases", []) if isinstance(c, dict)]
            L += ["## Q4 the 14 widths on synthetic weights (MEASURED)", "", f"- numerics {q4.get('numerics_verdict')} ({len(cs)} cases; worst vs oracle "
                  f"{fmt(worst([c.get('vs_oracle') for c in cs]))}, worst vs stock {fmt(worst([c.get('vs_marlin') for c in cs]))}); soak "
                  f"{q4.get('soak_verdict')} ({sum(1 for r in q4.get('soak', []) if isinstance(r, dict) and r.get('pass'))} of {len(q4.get('soak', []))} runs pass)", ""]
    except Exception as exc:  # noqa: BLE001
        L += [f"- Q2 / Q4 numbers unavailable ({type(exc).__name__})", ""]
    return L


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    root = Path(ap.parse_args(argv).results)
    ev = Ev()
    states = {name: stage_state(root, d, name) for d, name in STAGES}
    check_stages(ev, root, states)
    tm = cfg = None
    try:
        tm = json.loads((MAN / "tensor_map.json").read_text())["tensors"]
        cfg = json.loads((MAN / "official/config.json").read_text())
    except Exception:  # noqa: BLE001
        pass
    checks = {"q5build": lambda r: check_q5(ev, r), "stockwarm": lambda r: check_stockwarm(ev, r), "q1": lambda r: check_q1(ev, r),
              "q3": lambda r: check_q3(ev, r), "q2": lambda r: check_q2(ev, r, tm, cfg), "q4": lambda r: check_q4(ev, r)}
    for name, fn in checks.items():
        if states[name]["state"] == "OK":
            try:
                fn(states[name]["record"])
            except Exception as exc:  # noqa: BLE001  (a malformed record never crashes the validator into silence)
                ev.X.append(f"{name}: malformed record ({type(exc).__name__}: {exc})")
    fetch = check_fetch(ev, root)
    check_cleanup(ev, root)
    if ev.B:
        verdict, rc = f"REALPROBE BLOCKER ({len(ev.B)}): stop the first check and go to Yannic", 1
    elif ev.X:
        verdict, rc = f"REALPROBE INVALID EVIDENCE ({len(ev.X)}): treated as a BLOCKER; nothing here may be used; go to T3 and Yannic", 1
    elif ev.T3:
        verdict, rc = "REALPROBE FETCH FAILED CLOSED: real-weight questions not answered; stop and tell T3", 4
    elif ev.I:
        verdict, rc = f"REALPROBE NO BLOCKER IN WHAT RAN; INCOMPLETE ({len(ev.I)} items)", 3
    else:
        verdict, rc = "REALPROBE NO BLOCKER; COMPLETE", 0
    st_out = {k: {x: y for x, y in v.items() if x != "record"} for k, v in states.items()}
    out = {"verdict": verdict, "exit": rc, "blockers": ev.B, "invalid": ev.X, "stop_tell_t3": ev.T3, "incomplete": ev.I, "reports": ev.R,
           "stages": st_out, "fetch": fetch, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (root / "SUMMARY.json").write_text(json.dumps(out, indent=1, default=str))
    L = [f"# M0d real-weight probe (round 3): summary ({out['generated_utc']})", "", f"**{verdict}**", "",
         "Validator: box/rp_summary.py (PREREG_v3.md section 3). Every pass is re-derived from raw records; the raw tables are in the stage "
         "JSON files (see tools in README).", ""]
    for title, lst in (("Blockers", ev.B), ("INVALID evidence", ev.X), ("Fetch failed closed (tell T3)", ev.T3), ("Incomplete (not a pass)", ev.I),
                       ("Report only (named for T3)", ev.R)):
        L += [f"## {title}", ""] + ([f"- {x}" for x in lst] or ["- none"]) + [""]
    L += tables(states)
    L += ["## Stages", "", "| stage | state | rc | last progress |", "|---|---|---|---|"]
    L += [f"| {k} | {v['state']} | {v.get('rc')} | {v.get('progress')} |" for k, v in st_out.items()] + [""]
    L += ["Not established: real activations, TP8 / EP8, the full model, DFlash acceptance, exact-token agreement, TTFT, throughput; layers other "
          "than 1, 2, 31, 59 numerically; unsampled scale outliers; the judge's user / mounts / CPU quota. No timing result is claimed.", ""]
    (root / "REPORT.md").write_text("\n".join(L) + "\n")
    print(verdict)
    for tag, lst in (("BLOCKER", ev.B), ("INVALID", ev.X), ("TELL T3", ev.T3), ("INCOMPLETE", ev.I)):
        for x in lst[:25]:
            print(f"  {tag} {x}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
