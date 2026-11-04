#!/usr/bin/env python3
"""Summary of one real-weight probe batch, ROUND 2 (stdlib only, no torch): applies PREREG_v2.md's rules FAIL-CLOSED.

  python3 -I serving/m0_20261104_realprobe/box/rp_summary.py --results <results dir>

Round 2 (Sol RP-S1 / RP-S2, Kimi R1, T3 decisions 1, 2, 4): a stage's own verdict never counts as evidence. Every question
needs its full pre-registered inventory (exact keys, each exactly once, every mandatory field present and finite), and
every pass is RE-DERIVED here from the raw observations with the constants sealed below (not read from the record).
Producer aggregates (lists of failures, verdicts, booleans) are only cross-checked: a disagreement is INVALID evidence.
Every stage log is scanned in full. Writes SUMMARY.json and REPORT.md.

Exit: 0 NO BLOCKER and every question complete; 1 BLOCKER (stop the first check, go to Yannic) or INVALID evidence
(malformed, duplicated or contradictory records: nothing in the batch may be used; treated as a blocker); 4 the fetch
failed closed (tell T3); 3 no blocker in what ran but INCOMPLETE (including an OOM'd or not-fast Q5, never complete).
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

HERE = Path(__file__).resolve().parent
MAN = HERE.parent / "manifest"
# ---------------------------------------------------------------------------------------------- sealed constants (PREREG_v2)
STAGES = (("01_q5build", "q5build"), ("01b_stockwarm", "stockwarm"), ("02_q1", "q1"), ("03_q3", "q3"), ("04_q2", "q2"),
          ("05_q4", "q4"), ("06_q5nonroot", "q5nonroot"))
REQUIRED = ("q5build", "stockwarm", "q1", "q3", "q2", "q4")    # q5nonroot is a report-only control
TIMEOUT_RC = (124, 137)
ILLEGAL = re.compile(r"illegal memory access|an illegal instruction|unspecified launch failure|misaligned address|"
                     r"CUDA error|cudaErrorLaunchFailure|device-side assert", re.I)
OOM = re.compile(r"out of memory|OutOfMemoryError|CUDA_ERROR_OUT_OF_MEMORY", re.I)
RANKS = tuple(range(8))
Q1_LAYERS = (1, 59, 2, 31)
Q1_FIRST = 1
FULL_SIZES = (1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 32, 128, 256, 385, 400)      # the frozen module's _FULL_SIZES
LAYER_SIZES = (16, 128)                                                     # its _LAYER_SIZES
ISO_SIZES = (32, 128)                                                       # its _ISOLATION_SIZES
FULL_LABELS = tuple(f"T{t}" for t in FULL_SIZES) + ("T<8 pooled",) + tuple(f"iso{t}" for t in ISO_SIZES) + ("empty",)
SHORT_LABELS = tuple(f"T{t}" for t in LAYER_SIZES) + tuple(f"iso{t}" for t in ISO_SIZES) + ("empty",)
ROW_TOL, BATCH_TOL, EXPERT_TOL, POOLED_TOL = 5.2e-3, 1.2e-3, 2.8e-3, 1.0e-3   # the module's bounds, strict <
NATIVES = ("gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2", "down_proj", "down_proj_weight_scale",
           "down_proj_weight_scale_2")
Q1_FORWARD_T = (1, 8, 256)
Q5_FORWARD_T = (1, 8, 32, 256)
JUDGE_WIDTHS = (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256)
Q3_T = (1, 4) + JUDGE_WIDTHS
Q3_CASES = tuple(f"{f}{t}" for f in ("R", "E") for t in Q3_T) + ("iso32R", "iso128R")
Q3_SUM_CASES = tuple(f"{f}{t}" for f in ("R", "E") for t in Q3_T)
NVFP4_LAYERS = tuple(range(1, 61))
Q4_T = (24, 40, 48, 56, 80, 96, 112, 144, 160, 176, 192, 208, 224, 240)
Q4_PLAN = [("board", lo, "default") for lo in (0, 32, 64, 96, 128, 160, 192, 224)] + [("board", 0, "swapped"), ("board", 224, "swapped"),
           ("late", 96, "default"), ("late", 96, "swapped"), ("early", 96, "default")]
Q4_UNI = {("board", "default"), ("late", "default"), ("late", "swapped")}
Q4_SOAK_N, Q4_SOAK_K, Q4_SOAK_SYNCED = 300, 8, 3
STOCK_FLOOR = {"batch": 1.5e-3, "row": 7.5e-3}
STOCK_AA_MULT, BIT_MARGIN, MEDIAN_MAX = 4.0, 0.10, 1e-3
SOAK_VS_SYNCED_MAX, SOAK_VS_ORACLE_MAX = 1e-3, 1.5 * 1.2e-3
STOCKWARM_T = (1, 4, 8, 16, 24, 32, 64, 128, 256)
POST_NORM_EPS = 1e-8


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return None


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def nint(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def fmt(v, spec=".3e") -> str:
    return format(v, spec) if finite(v) else str(v)


class Ev:
    """Collected outcomes: B blockers, X invalid evidence, T3 fetch failed closed, I incomplete, R report-only."""

    def __init__(self):
        self.B, self.X, self.T3, self.I, self.R = [], [], [], [], []


def scan_logs(root: Path) -> dict:
    """Every *.log under every stage directory, read WHOLE (no window), plus the fetcher log."""
    hits = {}
    files = []
    for d, name in STAGES:
        if (root / d).exists():
            files += [(name, f) for f in sorted((root / d).rglob("*.log"))]
    if (root / "fetch/fetcher.log").exists():
        files.append(("fetch", root / "fetch/fetcher.log"))
    for name, f in files:
        try:
            txt = f.read_text(errors="replace")
        except OSError as exc:
            hits.setdefault(name, []).append(f"{f.name}: unreadable ({exc})")
            continue
        for m in ILLEGAL.finditer(txt):
            hits.setdefault(name, []).append(f"{f.relative_to(root)}: '{m.group(0)}'")
            break
    return hits


def stage_state(root: Path, d: str, name: str) -> dict:
    sd = root / d
    st = {"stage": name, "dir": d}
    if (root / f"{d}.skipped").exists():
        st["state"] = "SKIPPED"
        st["why"] = (root / f"{d}.skipped").read_text().strip()[:300]
        return st
    if not sd.exists():
        st["state"] = "NOT RUN"
        return st
    rc_txt = (sd / "exitcode").read_text().strip() if (sd / "exitcode").exists() else None
    st["rc"] = int(rc_txt) if rc_txt and rc_txt.lstrip("-").isdigit() else rc_txt
    prog = (sd / "run/progress.txt").read_text().splitlines() if (sd / "run/progress.txt").exists() else []
    st["progress"] = prog[0] if prog else None
    js = load(sd / f"run/stage_{name}.json")
    st["json"] = js is not None
    st["verdict"] = (js or {}).get("verdict") if isinstance(js, dict) else None
    st["error"] = (js or {}).get("error") if isinstance(js, dict) else None
    if st["rc"] in TIMEOUT_RC:
        st["state"] = "CAPPED-WAITING" if (st["progress"] or "").startswith("wait:") else "HANG"
    elif st["rc"] is None:
        st["state"] = "NO EXIT CODE"
    elif st["rc"] == 0 and isinstance(js, dict) and st["verdict"] != "CRASH":
        st["state"] = "OK"
    elif st["rc"] == 0 and not isinstance(js, dict):
        st["state"] = "NO RECORD"
    else:
        st["state"] = "CRASH"
    st["oom"] = bool(OOM.search(str(st.get("error") or "")))
    return st


def stage_rules(ev: Ev, states: dict, hits: dict) -> None:
    for name in REQUIRED + ("q5nonroot",):
        st = states.get(name, {})
        s = st.get("state")
        tag = f"stage {name}"
        if name == "q5nonroot":   # report-only control: its outcome is a finding, never a pass or a blocker by itself
            ev.R.append(f"{tag} (report-only non-root control): {s} rc {st.get('rc')} {str(st.get('error') or '')[:160]}")
            continue
        if s == "HANG":
            ev.B.append(f"B1 hang: {tag} killed by its cap during '{st.get('progress')}' (rc {st.get('rc')})")
        elif s in ("CRASH", "NO EXIT CODE"):
            lab = " (reads as OOM)" if st.get("oom") else ""
            ev.B.append(f"B1 crash{lab}: {tag} {s} rc {st.get('rc')}: {str(st.get('error'))[:200]}")
        elif s == "NO RECORD":
            ev.X.append(f"{tag}: exit 0 without a readable stage record")
        elif s == "CAPPED-WAITING":
            ev.I.append(f"{tag} capped while waiting for data ({st.get('progress')})")
        elif s in ("NOT RUN", "SKIPPED"):
            ev.I.append(f"{tag} {s}{': ' + st.get('why', '') if st.get('why') else ''}")
    for name, lst in hits.items():
        ev.B.append(f"B1 illegal access / CUDA error text in {name}'s log (whole-file scan): {lst[0]}")


def keyed(items, keyf, expected, what: str, ev: Ev):
    """{key: item} for the expected keys; duplicates / unexpected keys are INVALID; missing keys are returned."""
    out, seen = {}, set()
    for it in items if isinstance(items, list) else []:
        try:
            k = keyf(it)
        except Exception:  # noqa: BLE001
            ev.X.append(f"{what}: a record without its key fields ({str(it)[:120]})")
            continue
        if k in seen:
            ev.X.append(f"{what}: duplicate record {k}")
            continue
        seen.add(k)
        if k not in expected:
            ev.X.append(f"{what}: unexpected record {k}")
            continue
        out[k] = it
    if not isinstance(items, list):
        ev.X.append(f"{what}: record list missing or not a list")
    return out, [k for k in expected if k not in out]


# ---------------------------------------------------------------------------------------------- Q5
def check_q5(ev: Ev, rec, ok_stage: bool) -> dict:
    info = {"answered": False}
    if not ok_stage:
        return info
    if not isinstance(rec, dict):
        ev.X.append("Q5: no record")
        return info
    if str(rec.get("verdict", "")).startswith("NOT RUN"):
        ev.I.append(f"Q5 NOT ANSWERED: {rec.get('verdict')} (gate {rec.get('memory_gate')})")
        return info
    ranks, missing = keyed(rec.get("ranks"), lambda r: r["rank"], RANKS, "Q5 ranks", ev)
    for r in missing:
        ev.B.append(f"B6 Q5 rank {r}: no record")
    good = 0
    for r, x in sorted(ranks.items()):
        text = " ".join(str(v) for v in [x.get("error"), x.get("reason")] + list(x.get("log") or []) + list(x.get("give_up") or []))
        oom = bool(x.get("oom")) or bool(OOM.search(text))
        crashed = x.get("rc") != 0 or x.get("verdict") in ("CRASH", "NO RECORD")
        build_fail = bool(x.get("give_up")) or any(k in text for k in ("extension build", "build/load", "_StartupDeadline"))
        if crashed or build_fail:
            if oom:
                ev.I.append(f"Q5 OOM (reads as OOM, not a pass, not a build verdict): rank {r} rc {x.get('rc')}: {text[:200]}")
            else:
                ev.B.append(f"B6 default-environment build / rank failure: Q5 rank {r} rc {x.get('rc')} verdict {x.get('verdict')}: {text[:200]}")
            continue
        if x.get("verdict") != "OK" or x.get("path") != "FAST":
            if oom:
                ev.I.append(f"Q5 OOM fallback (reads as OOM, not a guard fallback, not a pass): rank {r}: {text[:200]}")
            else:
                ev.I.append(f"Q5 NOT ANSWERED: rank {r} not fast without a build failure: {text[:200]}")
            continue
        d = x.get("defines")
        dok = (isinstance(d, list) and len(d) == 2 and all(isinstance(t, list) for t in d)
               and all("-DOKC_MRND=2" in t and "-DOKC_DET=1" in t and "-DOKC_WGS=1" in t and "-DOKC_PRMTSC=1" in t and "-DOKC_SC6W=1" in t for t in d)
               and "-DOKC_WGSDAI=0" not in d[0] and "-DOKC_WGSDAI=0" in d[1])
        if not dok or x.get("build") != "SC6":
            ev.X.append(f"Q5 rank {r}: FAST but its defines / build are not the default SC6 pair ({x.get('build')}, {str(d)[:160]})")
            continue
        fw, fmiss = keyed(x.get("forwards"), lambda f: f["T"], Q5_FORWARD_T, f"Q5 rank {r} forwards", ev)
        if fmiss:
            ev.X.append(f"Q5 rank {r}: FAST but forwards missing at T {fmiss}")
            continue
        bad = [t for t, f in fw.items() if not nint(f.get("nonfinite"))]
        if bad:
            ev.X.append(f"Q5 rank {r}: forward nonfinite count missing at T {bad}")
            continue
        nf = [t for t, f in fw.items() if f["nonfinite"] > 0]
        if nf:
            ev.B.append(f"B2 nonfinite: Q5 rank {r} at T {nf}")
            continue
        good += 1
    info["answered"] = good == len(RANKS)
    mem = rec.get("memory")
    if not isinstance(mem, dict) or not finite(mem.get("peak_used_gib")):
        ev.I.append("Q5: the measured 8-rank device-memory peak is not recorded")
    else:
        ev.R.append(f"Q5 MEASURED device memory: peak {mem['peak_used_gib']} GiB used of {mem.get('total_gib')} GiB "
                    f"(+{mem.get('peak_over_baseline_gib')} GiB over the pre-race baseline; 80 GB card headroom "
                    f"{round(74.5 - mem['peak_used_gib'], 1) if finite(mem['peak_used_gib']) else '?'} GiB)")
    prod_pass = rec.get("verdict") == "PASS"
    if prod_pass != info["answered"] and not ev.B:
        ev.X.append(f"Q5: producer verdict {rec.get('verdict')} contradicts the re-derived {good}/8 fast ranks")
    if not rec.get("libraries_under_build_root"):
        ev.R.append(f"Q5: libraries not all under the default build root {rec.get('build_root')}: {rec.get('libraries')}")
    return info


# ---------------------------------------------------------------------------------------------- stock warm-up
def check_stockwarm(ev: Ev, rec, ok_stage: bool) -> None:
    if not ok_stage:
        return
    if not isinstance(rec, dict):
        ev.X.append("stockwarm: no record")
        return
    calls, missing = keyed(rec.get("calls"), lambda c: c["T"], STOCKWARM_T, "stockwarm calls", ev)
    if missing:
        ev.I.append(f"stockwarm: no first-call record at T {missing}")
    for t, c in calls.items():
        if not finite(c.get("first_s")) or not nint(c.get("nonfinite")):
            ev.X.append(f"stockwarm T{t}: first-call time or nonfinite count missing")
        elif c["nonfinite"]:
            ev.R.append(f"stockwarm T{t}: STOCK output nonfinite ({c['nonfinite']})")


# ---------------------------------------------------------------------------------------------- Q1
def gate_pass(g: dict):
    """Re-derived from the values with the sealed bounds; None when a needed value is missing / not finite."""
    lab = g.get("label", "")
    if lab == "empty":
        return (g.get("pass") is True and g.get("max_abs") == 0) if "max_abs" in g else None
    if lab == "T<8 pooled":
        return g["batch"] < POOLED_TOL if finite(g.get("batch")) else None
    nf = g.get("nonfinite")
    if not nint(nf) or not finite(g.get("row")):
        return None
    if lab.startswith("iso"):
        if not (finite(g.get("batch")) and finite(g.get("expert"))):
            return None
        return nf == 0 and g["batch"] < BATCH_TOL and g["row"] < ROW_TOL and g["expert"] < EXPERT_TOL
    t = int(lab[1:])
    if t < 8:
        return nf == 0 and g["row"] < ROW_TOL
    if not finite(g.get("batch")):
        return None
    ok = nf == 0 and g["batch"] < BATCH_TOL and g["row"] < ROW_TOL
    if t == 128:
        ok = ok and g.get("touched_local_experts") == 32
    return ok


def expected_build(sb) -> str:
    if not isinstance(sb, dict) or not nint(sb.get("outside_prmt")) or not nint(sb.get("below_0x40")) or not nint(sb.get("bytes")) or sb["bytes"] == 0:
        return None
    return "LUT" if sb["outside_prmt"] else ("PRMT" if sb["below_0x40"] else "SC6")


def defines_ok(d, build) -> bool:
    if not (isinstance(d, list) and len(d) == 2 and all(isinstance(t, list) for t in d)):
        return False
    for t in d:
        if not ("-DOKC_MRND=2" in t and "-DOKC_DET=1" in t and "-DOKC_WGS=1" in t):
            return False
        if ("-DOKC_PRMTSC=1" in t) != (build in ("SC6", "PRMT")) or ("-DOKC_SC6W=1" in t) != (build == "SC6"):
            return False
    return "-DOKC_WGSDAI=0" not in d[0] and "-DOKC_WGSDAI=0" in d[1]


def check_q1(ev: Ev, rec, ok_stage: bool) -> None:
    if not ok_stage:
        return
    if not isinstance(rec, dict):
        ev.X.append("Q1: no record")
        return
    exp = [(L, r) for L in Q1_LAYERS for r in RANKS]
    items, missing = keyed(rec.get("items"), lambda i: (i["layer"], i["rank"]), exp, "Q1 items", ev)
    unmeasured = list(missing)
    for (L, r), it in items.items():
        tag = f"L{L} r{r}"
        p = it.get("path")
        text = " ".join(str(it.get(k) or "") for k in ("reason", "error")) + " " + " ".join(str(x) for x in it.get("log") or [])
        oom = bool(it.get("oom")) or bool(OOM.search(text))
        if p == "ERROR":
            ev.B.append(f"B1 crash{' (reads as OOM)' if oom else ''}: Q1 {tag} raised {str(it.get('error'))[:200]}")
            continue
        if p in ("NO DATA", "NO TIME"):
            unmeasured.append((L, r))
            continue
        mode = it.get("admission_mode")
        if p == "FALLBACK":
            if oom:
                ev.B.append(f"B3 fallback ON CUDA OOM (reads as OOM, not a weight refusal; serving would run this layer on stock too): Q1 {tag}: {text[:200]}")
            else:
                ev.B.append(f"B3 fallback in serving's admission mode ({mode}): Q1 {tag}: {str(it.get('reason'))[:220]}")
            continue
        if p != "FAST":
            ev.X.append(f"Q1 {tag}: unknown path {p!r}")
            continue
        want_mode = "full" if L == Q1_FIRST else None
        if mode not in ("full", "short") or (want_mode and mode != want_mode) or mode != it.get("admission_expected", mode):
            ev.X.append(f"Q1 {tag}: admission mode {mode!r} (expected {it.get('admission_expected')!r}; layer 1 must run the full sweep)")
            continue
        eb = expected_build(it.get("scale_bytes"))
        if eb is None or it.get("build") != eb or it.get("expected_build") != eb:
            ev.X.append(f"Q1 {tag}: build {it.get('build')} / recorded expectation {it.get('expected_build')} vs bytes-derived {eb}")
            continue
        if eb == "LUT":
            ev.B.append(f"B4 LUT: Q1 {tag} selected the LUT build")
        elif eb == "PRMT":
            ev.R.append(f"Q1 {tag}: plain PRMT build (not SC6): an extra cold build at startup")
        if not defines_ok(it.get("defines"), eb):
            ev.X.append(f"Q1 {tag}: defines are not the frozen default pair for build {eb}: {str(it.get('defines'))[:200]}")
            continue
        if sorted(it.get("natives_freed") or []) != sorted(NATIVES):
            ev.X.append(f"Q1 {tag}: FAST but the hook did not free the 6 native tensors ({it.get('natives_freed')})")
            continue
        g_ = it.get("guards") or {}
        if g_.get("check_layer") is not None or g_.get("serving_mode") is not None or g_.get("use_marlin") is not True:
            ev.X.append(f"Q1 {tag}: FAST while a guard refuses or the class is not on Marlin ({g_})")
            continue
        rp = it.get("replay")
        gates, gmiss = keyed((rp or {}).get("gates"), lambda g: g["label"], FULL_LABELS, f"Q1 {tag} replay gates", ev)
        if gmiss:
            ev.X.append(f"Q1 {tag}: FAST without the recomputed gates {gmiss[:6]}")
            continue
        nfg = [k for k, g in gates.items() if nint(g.get("nonfinite")) and g["nonfinite"] > 0]
        if nfg:
            ev.B.append(f"B2 nonfinite: Q1 {tag} self-test recomputation {nfg}")
        serving = FULL_LABELS if mode == "full" else SHORT_LABELS
        derived = {k: gate_pass(g) for k, g in gates.items()}
        undef = [k for k, v in derived.items() if v is None]
        if undef:
            ev.X.append(f"Q1 {tag}: recomputed gate values missing / not finite: {undef[:6]}")
            continue
        sfail = [k for k in serving if not derived[k]]
        if sfail:
            ev.X.append(f"Q1 {tag}: the module admitted (FAST, {mode} sweep) but the recomputation fails {sfail}: contradictory")
            continue
        ffail = [k for k in FULL_LABELS if not derived[k]]
        if ffail and L != Q1_FIRST:
            vals = "; ".join(f"{k} {fmt(gates[k].get('batch') if 'pooled' in k else gates[k].get('row'))}" for k in ffail[:4])
            ev.R.append(f"Q1 FORCED FULL SWEEP WOULD FAIL (report-only, for T3): L{L} r{r} gates {ffail} ({vals})")
        if it.get("replay_matches_module_log") is not True:
            ev.X.append(f"Q1 {tag}: the recomputation does not reproduce the module's logged self-test string")
            continue
        fw, fmiss = keyed(it.get("forwards"), lambda f: f["T"], Q1_FORWARD_T, f"Q1 {tag} forwards", ev)
        if fmiss or any(not nint(f.get("nonfinite")) for f in fw.values()):
            ev.X.append(f"Q1 {tag}: FAST without its forward records at T {fmiss or 'with missing counts'}")
            continue
        nf = [t for t, f in fw.items() if f["nonfinite"] > 0]
        if nf:
            ev.B.append(f"B2 nonfinite: Q1 {tag} forward T {nf}")
    if unmeasured:
        ev.I.append(f"Q1: {len(unmeasured)} of {len(exp)} (layer, rank) items not measured: {unmeasured[:8]}")
    l1 = [r for r in RANKS if (Q1_FIRST, r) in unmeasured]
    if l1:
        ev.I.append(f"Q1: layer 1 (serving's first-layer full sweep) unmeasured on ranks {l1}")


# ---------------------------------------------------------------------------------------------- Q3
CASE_FIELDS = ("vs_marlin", "row_vs_marlin", "marlin_bit_equal")
AA_FIELDS = ("batch", "row", "bit")


def case_ok(c) -> bool:
    nf = c.get("nonfinite")
    return (all(finite(c.get(k)) for k in CASE_FIELDS) and isinstance(c.get("stock_aa"), dict)
            and all(finite(c["stock_aa"].get(k)) for k in AA_FIELDS) and isinstance(nf, dict)
            and all(nint(nf.get(k)) for k in ("m0d", "stock_a1", "stock_a2", "stock_b")))


def check_q3(ev: Ev, rec, ok_stage: bool) -> None:
    if not ok_stage:
        return
    if not isinstance(rec, dict):
        ev.X.append("Q3: no record")
        return
    raw = rec.get("items") if isinstance(rec.get("items"), list) else []
    layer_level = [i for i in raw if isinstance(i, dict) and "rank" not in i]
    no_layer = {i.get("layer") for i in layer_level}
    exp = [(L, r) for L in Q1_LAYERS for r in RANKS if L not in no_layer]
    items, missing = keyed([i for i in raw if isinstance(i, dict) and "rank" in i], lambda i: (i["layer"], i["rank"]), exp, "Q3 items", ev)
    if not isinstance(rec.get("items"), list):
        ev.X.append("Q3: item list missing")
    unmeasured = list(missing) + [(L, r) for L in no_layer for r in RANKS]
    full_layers = []
    for L in Q1_LAYERS:
        fast_ranks = 0
        for r in RANKS:
            it = items.get((L, r))
            if it is None:
                continue
            tag = f"L{L} r{r}"
            s = it.get("status")
            oom = bool(it.get("oom")) or bool(OOM.search(str(it.get("error") or "") + str(it.get("prepare_log") or "")))
            if s == "ERROR":
                ev.B.append(f"B1 crash{' (reads as OOM)' if oom else ''}: Q3 {tag} raised {str(it.get('error'))[:200]}")
                continue
            if s == "FALLBACK":
                ev.B.append(f"B3 fallback{' ON CUDA OOM (reads as OOM)' if oom else ''}: Q3 {tag}: {str(it.get('prepare_log'))[:200]}")
                continue
            if s in ("NO DATA", "NO TIME"):
                unmeasured.append((L, r))
                continue
            if s != "FAST":
                ev.X.append(f"Q3 {tag}: unknown status {s!r}")
                continue
            if it.get("build") == "LUT":
                ev.B.append(f"B4 LUT: Q3 {tag}")
            cases, cmiss = keyed(it.get("cases"), lambda c: c["case"], Q3_CASES, f"Q3 {tag} cases", ev)
            if cmiss:
                ev.X.append(f"Q3 {tag}: FAST with {len(cmiss)} of {len(Q3_CASES)} cases missing ({cmiss[:4]})")
                continue
            bad = [k for k, c in cases.items() if not case_ok(c)]
            if bad:
                ev.X.append(f"Q3 {tag}: cases with missing / non-finite metrics {bad[:4]}")
                continue
            for k, c in cases.items():
                if c["nonfinite"]["m0d"]:
                    ev.B.append(f"B2 nonfinite: Q3 {tag} {k}: {c['nonfinite']['m0d']} M0d elements")
                st = {a: v for a, v in c["nonfinite"].items() if a != "m0d" and v}
                if st:
                    ev.R.append(f"Q3 {tag} {k}: STOCK nonfinite {st}")
            fast_ranks += 1
        if fast_ranks == len(RANKS):
            full_layers.append(L)
    sums_all = rec.get("layer_sums") if isinstance(rec.get("layer_sums"), list) else None
    if sums_all is None:
        ev.X.append("Q3: layer_sums missing")
        sums_all = []
    for L in full_layers:
        sums, smiss = keyed([c for c in sums_all if isinstance(c, dict) and c.get("layer") == L], lambda c: c["case"], Q3_SUM_CASES,
                            f"Q3 L{L} eight-rank sums", ev)
        if smiss:
            ev.X.append(f"Q3 L{L}: all 8 ranks measured but {len(smiss)} of {len(Q3_SUM_CASES)} eight-rank sums absent")
            continue
        if any(not case_ok(c) for c in sums.values()):
            ev.X.append(f"Q3 L{L}: eight-rank sums with missing / non-finite metrics")
            continue
        for k, c in sums.items():
            if c["nonfinite"]["m0d"]:
                ev.B.append(f"B2 nonfinite: Q3 layer sum L{L} {k}")
    stray = [c.get("layer") for c in sums_all if isinstance(c, dict) and c.get("layer") not in full_layers]
    if stray:
        ev.X.append(f"Q3: eight-rank sums for layers without 8 measured ranks: {sorted(set(stray), key=str)}")
    if unmeasured:
        ev.I.append(f"Q3: {len(unmeasured)} of {len(Q1_LAYERS) * len(RANKS)} (layer, rank) items not measured")
    ev.R.append("Q3 is a CONDITIONAL PROXY measurement (PREREG_v2 section 5): never a go/no-go input for the first check, never an "
                "agreement or token-flip estimate")


# ---------------------------------------------------------------------------------------------- Q2
WANT_HDR = {"gate_up_proj": ("U8", [256, 8192, 2048]), "gate_up_proj_weight_scale": ("F8_E4M3", [256, 8192, 256]),
            "gate_up_proj_weight_scale_2": ("F32", [256, 2]), "down_proj": ("U8", [256, 4096, 2048]),
            "down_proj_weight_scale": ("F8_E4M3", [256, 4096, 256]), "down_proj_weight_scale_2": ("F32", [256]),
            "gate_up_proj_input_scale": ("F32", [256, 2]), "down_proj_input_scale": ("F32", [256]), "post_expert_norm.weight": ("BF16", [4096])}


def header_ok_from_map(tm, L: int):
    if tm is None:
        return None
    for s, (dt, shape) in WANT_HDR.items():
        t = tm.get(f"model.language_model.layers.{L}.mlp.experts.{s}")
        if not t or t.get("dtype") != dt or t.get("shape") != shape:
            return False
    return True


def check_q2(ev: Ev, rec, ok_stage: bool, tm, cfg) -> None:
    if not ok_stage:
        return
    if not isinstance(rec, dict):
        ev.X.append("Q2: no record")
        return
    if cfg is None or not finite((cfg.get("text_config", cfg) or {}).get("post_norm_eps")):
        ev.X.append("Q2: the pinned official config.json is unreadable here")
    elif float(cfg.get("text_config", cfg)["post_norm_eps"]) != POST_NORM_EPS:
        ev.B.append("B3 certain fallback: the official config's post_norm_eps != the kernel's 1e-8")
    layers, missing = keyed(rec.get("layers"), lambda x: x["layer"], NVFP4_LAYERS, "Q2 layers", ev)
    if missing:
        ev.X.append(f"Q2: {len(missing)} of 60 layer records absent ({missing[:6]})")
    der_guard, der_lut, der_prmt, nodata, uncovered = [], [], [], [], []
    for L, x in sorted(layers.items()):
        hdr = header_ok_from_map(tm, L)
        if hdr is None:
            ev.X.append("Q2: the pinned tensor map is unreadable here")
            break
        if not hdr:
            ev.B.append(f"B3 certain fallback: Q2 layer {L}: the checkpoint header does not hold the fast path's tensors")
        if x.get("header_ok") is not hdr:
            ev.X.append(f"Q2 layer {L}: recorded header_ok {x.get('header_ok')} != re-derived {hdr}")
        if x.get("excluded") != [False, False]:
            ev.B.append(f"B3 certain fallback: Q2 layer {L} excluded by the quant config ({x.get('excluded')})")
        if x.get("status") != "MEASURED":
            nodata.append(L)
            continue
        ranks, rmiss = keyed(x.get("ranks"), lambda y: y["rank"], RANKS, f"Q2 layer {L} guard ranks", ev)
        if rmiss:
            ev.X.append(f"Q2 layer {L}: guard records missing for ranks {rmiss}")
            continue
        refusals = {r: y.get("refusal") for r, y in ranks.items() if y.get("refusal") is not None}
        for r, why in refusals.items():
            ev.B.append(f"B3 certain fallback: Q2 layer {L} rank {r} guard refusal: {str(why)[:160]}")
        if refusals:
            der_guard.append(L)
        if bool(x.get("guards_pass_all_ranks")) == bool(refusals):
            ev.X.append(f"Q2 layer {L}: guards_pass_all_ranks {x.get('guards_pass_all_ranks')} contradicts the rank records")
        nf = x.get("norm") or {}
        if not nint(nf.get("inexact_elements")) or not isinstance(nf.get("kernel_norm_weight_ok"), bool):
            ev.X.append(f"Q2 layer {L}: norm exactness record incomplete")
        elif nf["kernel_norm_weight_ok"] != (nf["inexact_elements"] == 0):
            ev.X.append(f"Q2 layer {L}: kernel_norm_weight_ok contradicts inexact_elements")
        elif not nf["kernel_norm_weight_ok"] and len(refusals) != len(RANKS):
            ev.X.append(f"Q2 layer {L}: an inexact norm gain must refuse every rank")
        sbs, smiss = keyed(x.get("scale_bytes"), lambda y: y["rank"], RANKS, f"Q2 layer {L} scale bytes", ev)
        if smiss:
            ev.X.append(f"Q2 layer {L}: scale-byte records missing for ranks {smiss}")
            continue
        lut = prmt = False
        for r, sb in sbs.items():
            if not sb.get("experts"):
                uncovered.append((L, r))
                continue
            eb = expected_build(sb)
            if eb is None or sb.get("prmt") is not (eb in ("SC6", "PRMT")) or sb.get("sc6") is not (eb == "SC6"):
                ev.X.append(f"Q2 layer {L} rank {r}: scale-byte flags contradict the counts ({sb.get('prmt')}, {sb.get('sc6')}, {eb})")
                continue
            lut |= eb == "LUT"
            prmt |= eb == "PRMT"
        if lut:
            der_lut.append(L)
            ev.B.append(f"B4 LUT: Q2 layer {L}: a sampled scale byte outside 0x08..0x7E (that rank-layer selects the LUT build)")
        elif prmt:
            der_prmt.append(L)
            ev.R.append(f"Q2 layer {L}: a sampled scale byte below 0x40: plain PRMT build there (extra cold build)")
    for name, der in (("guard_failures", der_guard), ("lut_layers", der_lut), ("prmt_not_sc6_layers", der_prmt)):
        prod = rec.get(name)
        prod = sorted(g["layer"] if isinstance(g, dict) else g for g in prod) if isinstance(prod, list) else None
        if prod != sorted(der):
            ev.X.append(f"Q2: producer {name} {prod} != re-derived {sorted(der)}")
    if nodata:
        ev.I.append(f"Q2: {len(nodata)} of 60 layers without their small tensors ({nodata[:8]})")
    if uncovered:
        ev.R.append(f"Q2 UNCOVERED (no scale-byte sample): {len(uncovered)} (layer, rank) pairs, e.g. {uncovered[:6]}")


# ---------------------------------------------------------------------------------------------- Q4
def q4_inventory() -> list:
    inv = []
    for kind, lo, config in Q4_PLAN:
        inv += [(config, kind, lo, f"T{t}") for t in Q4_T]
        if (kind, config) in Q4_UNI:
            inv += [(config, kind, lo, f"uni{t}") for t in Q4_T]
    return inv


def q4_case_fail(c):
    """Re-derived qualification bounds (m0_box numerics_verdict, sealed constants): None if a field is missing."""
    aa = c.get("stock_aa")
    if not (nint(c.get("nonfinite")) and finite(c.get("vs_oracle")) and finite(c.get("row_vs_oracle")) and finite(c.get("vs_marlin"))
            and finite(c.get("row_vs_marlin")) and finite(c.get("marlin_bit_equal")) and isinstance(aa, dict)
            and all(finite(aa.get(k)) for k in ("batch", "row", "bit"))):
        return None
    why = []
    if c["nonfinite"]:
        why.append(f"nonfinite {c['nonfinite']}")
    if c.get("oracle_finite") is not True or aa.get("finite") is not True:
        why.append("oracle / stock A/A not finite")
    if c.get("indep_bit_equal") != 1.0:
        why.append(f"independent reference != module oracle ({c.get('indep_bit_equal')})")
    if not c["vs_oracle"] <= BATCH_TOL:
        why.append(f"vs oracle {c['vs_oracle']:.3e} > {BATCH_TOL}")
    if not c["row_vs_oracle"] <= ROW_TOL:
        why.append(f"row vs oracle {c['row_vs_oracle']:.3e} > {ROW_TOL}")
    if not c["vs_marlin"] <= max(STOCK_FLOOR["batch"], STOCK_AA_MULT * aa["batch"]):
        why.append(f"vs stock {c['vs_marlin']:.3e}")
    if not c["row_vs_marlin"] <= max(STOCK_FLOOR["row"], STOCK_AA_MULT * aa["row"]):
        why.append(f"row vs stock {c['row_vs_marlin']:.3e}")
    if not (aa["bit"] - BIT_MARGIN <= c["marlin_bit_equal"] <= 1.0):
        why.append(f"bit share {c['marlin_bit_equal']:.4f} < A/A {aa['bit']:.4f} - {BIT_MARGIN}")
    return why


def check_q4(ev: Ev, rec, ok_stage: bool) -> None:
    if not ok_stage:
        return
    if not isinstance(rec, dict):
        ev.X.append("Q4: no record")
        return
    inv = q4_inventory()
    cases, missing = keyed(rec.get("cases"), lambda c: (c["config"], c["kind"], c["lo"], c["case"]), inv, "Q4 cases", ev)
    if missing:
        ev.I.append(f"Q4 numerics: {len(missing)} of {len(inv)} pre-registered cases absent (e.g. {missing[:3]})")
    failed = 0
    for k, c in cases.items():
        why = q4_case_fail(c)
        if why is None:
            ev.X.append(f"Q4 {k}: mandatory metrics missing / not finite")
            continue
        if why:
            failed += 1
            pre = "B2 nonfinite" if any(w.startswith("nonfinite") for w in why) else "B5 Q4 numerics"
            ev.B.append(f"{pre}: {k}: {'; '.join(why)}")
    for config in ("default", "swapped"):
        vals = [c["vs_marlin"] for k, c in cases.items() if k[0] == config and finite(c.get("vs_marlin"))]
        if vals and not statistics.median(vals) <= MEDIAN_MAX:
            ev.B.append(f"B5 Q4 numerics: {config} median vs stock {statistics.median(vals):.3e} > {MEDIAN_MAX}")
            failed += 1
    blocks = {(k, lo, cfg) for k, lo, cfg in Q4_PLAN}
    preps, pmiss = keyed(rec.get("prepares"), lambda p: (p["kind"].split("@")[0], int(p["kind"].split("@")[1]), p["config"]), blocks, "Q4 prepares", ev)
    for k, p in preps.items():
        if p.get("path_ok") is not True:
            ev.B.append(f"B5 Q4 path gate: {k}: {p.get('path', p.get('defines'))}")
            failed += 1
    if pmiss and not missing:
        ev.X.append(f"Q4: prepare records missing for {pmiss} while every case is present")
    soak_keys = [(c, t) for c in ("default", "swapped") for t in Q4_T]
    soak, smiss = keyed(rec.get("soak"), lambda r: (r["config"], r["T"]), soak_keys, "Q4 soak runs", ev)
    if smiss:
        ev.I.append(f"Q4 soak: {len(smiss)} of {len(soak_keys)} (configuration, width) runs absent")
    for k, r in soak.items():
        need = ("N", "K", "synced", "fail", "nonfinite", "queued_bits_differ", "synced_bits_differ")
        if not all(nint(r.get(f)) for f in need) or not isinstance(r.get("synced_fail"), list) or not finite(r.get("max_vs_synced")) \
                or not finite(r.get("max_vs_oracle")):
            ev.X.append(f"Q4 soak {k}: mandatory counters missing")
            continue
        why = []
        if r["N"] < Q4_SOAK_N or r["K"] != Q4_SOAK_K or r["synced"] != Q4_SOAK_SYNCED:
            why.append(f"inventory N {r['N']} K {r['K']} synced {r['synced']}")
        if r["nonfinite"]:
            why.append(f"nonfinite {r['nonfinite']}")
        if r["fail"] or r["synced_fail"]:
            why.append(f"fail {r['fail']}, synced fail {len(r['synced_fail'])}")
        if r["queued_bits_differ"] or r["synced_bits_differ"]:
            why.append(f"NOT BIT-EXACT: queued {r['queued_bits_differ']}, synced {r['synced_bits_differ']}")
        if r.get("oracles_finite") is not True:
            why.append("oracle not finite")
        if not r["max_vs_synced"] <= SOAK_VS_SYNCED_MAX or not r["max_vs_oracle"] <= SOAK_VS_ORACLE_MAX:
            why.append(f"bounds: vs synced {r['max_vs_synced']:.2e}, vs oracle {r['max_vs_oracle']:.2e}")
        if why:
            failed += 1
            pre = "B2 nonfinite" if r["nonfinite"] else "B5 Q4 soak"
            ev.B.append(f"{pre} {k}: {'; '.join(why)}")
        elif r.get("pass") is not True:
            ev.X.append(f"Q4 soak {k}: producer pass {r.get('pass')} contradicts the re-derived pass")
    complete = not missing and not smiss
    if complete and not failed and (rec.get("numerics_verdict") != "PASS" or rec.get("soak_verdict") != "PASS"):
        ev.X.append(f"Q4: producer verdicts {rec.get('numerics_verdict')} / {rec.get('soak_verdict')} contradict the re-derived pass")


# ---------------------------------------------------------------------------------------------- fetch
def check_fetch(ev: Ev, root: Path, plan) -> dict:
    st = load(root / "fetch/fetch_state.json")
    ab = load(root / "fetch/FETCH_ABORT.json")
    if isinstance(st, dict) and ab and not st.get("abort"):
        st["abort"] = ab
    if st is None and ab:
        st = {"status": "aborted", "abort": ab}
    if st is None:
        ev.X.append("fetch: no fetch receipt (fetch_state.json)")
        return {}
    abort = st.get("abort")
    if abort:
        if abort.get("kind") in ("pin_mismatch", "missing_content_address", "fatal_http", "budget", "refused"):
            ev.T3.append(f"fetch aborted ({abort.get('kind')}): {abort.get('error')}")
        else:
            ev.I.append(f"fetch aborted ({abort.get('kind')}): {abort.get('error')}")
    if isinstance(plan, dict):
        if st.get("items_total") not in (None, len(plan.get("items", []))):
            ev.X.append(f"fetch: receipt items_total {st.get('items_total')} != plan {len(plan.get('items', []))}")
        if st.get("cap_bytes") not in (None, plan.get("cap_bytes")):
            ev.X.append(f"fetch: receipt cap {st.get('cap_bytes')} != plan cap {plan.get('cap_bytes')}")
        if st.get("mirror") not in (None, plan.get("mirror")):
            ev.X.append(f"fetch: receipt mirror {st.get('mirror')} != pinned {plan.get('mirror')}")
    if not nint(st.get("bytes_used") if st.get("bytes_used") is not None else 0):
        ev.X.append("fetch: bytes_used malformed")
    elif finite(st.get("cap_bytes")) and st.get("bytes_used", 0) > st["cap_bytes"]:
        ev.T3.append(f"fetch: {st['bytes_used']} B read > cap {st['cap_bytes']} B")
    if st.get("status") not in ("complete", "stopped", "aborted"):
        ev.I.append(f"fetch status {st.get('status')!r} (expected complete or stopped)")
    return st


# ---------------------------------------------------------------------------------------------- report
def report(d: dict) -> list:
    L = [f"# M0d real-weight probe (round 2): summary ({d['generated_utc']})", "", f"**{d['verdict']}**", "",
         "Rules: PREREG_v2.md (sealed; md5 in PINS_v2.md5). Every pass below is re-derived by rp_summary.py from the raw stage "
         "records; producer verdicts are cross-checked only.", ""]
    for title, key in (("Blockers (each stops the first check and goes to Yannic)", "blockers"),
                       ("INVALID evidence (malformed / duplicated / contradictory: do not use; go to T3)", "invalid"),
                       ("Stop and tell T3 (fetch failed closed)", "stop_tell_t3"), ("Incomplete (not measured, not a pass)", "incomplete"),
                       ("Report-only flags (named for T3; not blockers by themselves)", "reports")):
        L += [f"## {title}", ""] + ([f"- {b}" for b in d[key]] or ["- none"]) + [""]
    L += ["## Stages", "", "| stage | state | rc | producer verdict | last progress | P4 clocks (report) |", "|---|---|---|---|---|---|"]
    for name, st in d["stages"].items():
        L.append(f"| {name} | {st.get('state')} | {st.get('rc')} | {st.get('verdict')} | {st.get('progress')} | {d['p4'].get(name)} |")
    L.append("")
    f = d.get("fetch") or {}
    if f:
        L += ["## Fetch", "", f"- status {f.get('status')}, {f.get('items_done')}/{f.get('items_total')} items, "
              f"{(f.get('bytes_used') or 0) / 1e9:.3f} GB read of the {(f.get('cap_bytes') or 0) / 1e9:.1f} GB cap, {f.get('mb_per_s')} MB/s, "
              f"elapsed {f.get('elapsed_s')} s; client {f.get('client')}; abort {f.get('abort')}", ""]
    try:
        L += detail(d["recs"])
    except Exception as exc:  # noqa: BLE001  (detail tables never decide anything; the verdict above stands)
        L += [f"(detail tables unavailable: {type(exc).__name__}: {exc})", ""]
    L += ["## Not established by this batch", "",
          "- real activations; TP8 / EP8 collectives; the full model; DFlash acceptance; exact-token agreement; TTFT; throughput;",
          "- layers other than 1, 59, 2, 31 numerically (Q2: guards + sampled scale bytes only); scale outliers in unsampled experts;",
          "- the judge's user, mounts and CPU quota (Q5 runs the image-default root; the non-root control is report-only).",
          "- No timing result is claimed (clock dips are recorded, not gated).", ""]
    return L


def detail(recs: dict) -> list:
    L = []
    q5 = recs.get("q5build")
    if isinstance(q5, dict):
        L += ["## Q5 judge-default build (8 racing ranks)", "",
              f"- process {q5.get('process')}; overrides absent {q5.get('judge_default_env')}; build root {q5.get('build_root')}",
              f"- libraries {q5.get('libraries')}; ranks wall {q5.get('ranks_wall_s')} s; ready at the barrier {q5.get('ready_ranks')}",
              f"- memory {q5.get('memory')} (gate {q5.get('memory_gate')})",
              f"- files written outside mounts: {(q5.get('written_since_marker') or {}).get('n')} {(q5.get('written_since_marker') or {}).get('by_prefix')}", "",
              "| rank | rc | verdict | build | module build / repack / test s | hook wall s | max reserved GiB | last log |", "|---|---|---|---|---|---|---|---|"]
        for r in q5.get("ranks") or []:
            ms = r.get("module_seconds") or {}
            L.append(f"| {r.get('rank')} | {r.get('rc')} | {r.get('verdict')} | {r.get('build')} | {ms.get('build')} / {ms.get('repack')} / {ms.get('test')} | "
                     f"{r.get('hook_wall_s')} | {(r.get('memory_gib') or {}).get('max_reserved')} | {str((r.get('log') or [''])[-1])[:120]} |")
        L.append("")
    sw = recs.get("stockwarm")
    if isinstance(sw, dict):
        L += ["## Stock warm-up", "", f"- prepare {sw.get('prepare_s')} s; first / second call per T: "
              f"{[(c.get('T'), c.get('first_s'), c.get('second_s')) for c in sw.get('calls') or []]}", ""]
    q1 = recs.get("q1")
    if isinstance(q1, dict):
        L += ["## Q1 real hook, serving's admission mode (value / bound; strict <)", "",
              "| layer | rank | path | build | mode | worst T<8 row | pooled 28 rows | worst T>=8 batch | worst iso expert | forced full pass | replay = log |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for it in q1.get("items") or []:
            gates = {g.get("label"): g for g in (it.get("replay") or {}).get("gates") or []}
            sm = [g for k, g in gates.items() if k and k[0] == "T" and k[1:].isdigit() and int(k[1:]) < 8]
            bg = [g for k, g in gates.items() if k and k[0] == "T" and k[1:].isdigit() and int(k[1:]) >= 8]
            iso = [g for k, g in gates.items() if k and k.startswith("iso")]
            w = lambda lst, f: fmt(max((g.get(f) for g in lst if finite(g.get(f))), default=None))  # noqa: E731
            L.append(f"| {it.get('layer')} | {it.get('rank')} | {it.get('path')} | {it.get('build') or str(it.get('reason') or it.get('why') or it.get('error'))[:60]} | "
                     f"{it.get('admission_mode')} | {w(sm, 'row')} | {fmt((gates.get('T<8 pooled') or {}).get('batch'))} | {w(bg, 'batch')} | "
                     f"{w(iso, 'expert')} | {it.get('forced_full_pass')} | {it.get('replay_matches_module_log')} |")
        L.append("")
    q3 = recs.get("q3")
    if isinstance(q3, dict):
        per = {}
        for it in q3.get("items") or []:
            if it.get("status") == "FAST":
                for c in it.get("cases") or []:
                    per.setdefault(c.get("case"), []).append(c)
        L += ["## Q3 M0d vs stock vs stock A/A (CONDITIONAL PROXY, report only; never a go/no-go input)", "",
              f"- front end: {q3.get('front_end')}", "",
              "| case | n | vs stock max | median | stock A/A max | median | bit min | A/A bit min | local routes / token |", "|---|---|---|---|---|---|---|---|---|"]
        for name in Q3_CASES:
            cs = [c for c in per.get(name, []) if finite(c.get("vs_marlin"))]
            if not cs:
                continue
            aa = [c["stock_aa"]["batch"] for c in cs if finite((c.get("stock_aa") or {}).get("batch"))]
            lr = [c["local_routes"] / c["T"] for c in cs if finite(c.get("local_routes")) and finite(c.get("T")) and c["T"]]
            L.append(f"| {name} | {len(cs)} | {fmt(max(c['vs_marlin'] for c in cs))} | {fmt(statistics.median(c['vs_marlin'] for c in cs))} | "
                     f"{fmt(max(aa) if aa else None)} | {fmt(statistics.median(aa) if aa else None)} | "
                     f"{fmt(min(c.get('marlin_bit_equal', 1) for c in cs), '.4f')} | {fmt(min((c['stock_aa']['bit'] for c in cs), default=None), '.4f')} | "
                     f"{fmt(statistics.mean(lr) if lr else None, '.3f')} |")
        sums = q3.get("layer_sums") or []
        if sums:
            L += ["", "Eight-rank sums (FP32, one BF16 rounding; not NCCL; before post_expert_proj):", "",
                  "| layer | case | vs stock | stock A/A | bit | A/A bit |", "|---|---|---|---|---|---|"]
            for c in sums:
                L.append(f"| {c.get('layer')} | {c.get('case')} | {fmt(c.get('vs_marlin'))} | {fmt((c.get('stock_aa') or {}).get('batch'))} | "
                         f"{fmt(c.get('marlin_bit_equal'), '.4f')} | {fmt((c.get('stock_aa') or {}).get('bit'), '.4f')} |")
        L += ["", "Token-flip bound: NOT ESTIMATED by rule (PREREG_v2 section 5).", ""]
    q2 = recs.get("q2")
    if isinstance(q2, dict):
        meas = [x for x in q2.get("layers") or [] if x.get("status") == "MEASURED"]
        se = [x.get("sampled_experts", 0) for x in meas if isinstance(x.get("sampled_experts"), int)]
        L += ["## Q2 all 60 NVFP4 layers (guards; sampled scale bytes)", "",
              f"- measured layers {len(meas)}/60; sampled experts per layer min {min(se) if se else None}, median "
              f"{statistics.median(se) if se else None}, max {max(se) if se else None} of 256", ""]
    q4 = recs.get("q4")
    if isinstance(q4, dict):
        cs = [c for c in q4.get("cases") or [] if isinstance(c, dict)]
        L += ["## Q4 the 14 widths, synthetic weights (qualification rules, re-derived)", "",
              f"- {len(cs)} cases; worst vs oracle {fmt(max((c.get('vs_oracle') for c in cs if finite(c.get('vs_oracle'))), default=None))}; "
              f"soak runs {len(q4.get('soak') or [])}, queued replays {sum(r.get('N', 0) for r in q4.get('soak') or [] if isinstance(r.get('N'), int))}", ""]
    nr = recs.get("q5nonroot")
    if isinstance(nr, dict):
        L += ["## Non-root control (report only)", "", f"- {nr.get('process')}: {nr.get('outcome')} in {nr.get('seconds')} s; {nr.get('log')}", ""]
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    a = ap.parse_args(argv)
    root = Path(a.results)
    ev = Ev()
    states = {name: stage_state(root, d, name) for d, name in STAGES}
    recs = {name: load(root / d / f"run/stage_{name}.json") for d, name in STAGES}
    hits = scan_logs(root)
    stage_rules(ev, states, hits)
    plan = load(MAN / "fetch_plan.json")
    tm = (load(MAN / "tensor_map.json") or {}).get("tensors")
    cfg = load(MAN / "official/config.json")
    checks = (("q5build", lambda ok: check_q5(ev, recs["q5build"], ok)), ("stockwarm", lambda ok: check_stockwarm(ev, recs["stockwarm"], ok)),
              ("q1", lambda ok: check_q1(ev, recs["q1"], ok)), ("q3", lambda ok: check_q3(ev, recs["q3"], ok)),
              ("q2", lambda ok: check_q2(ev, recs["q2"], ok, tm, cfg)), ("q4", lambda ok: check_q4(ev, recs["q4"], ok)))
    for name, fn in checks:
        try:
            fn(states[name].get("state") == "OK")
        except Exception as exc:  # noqa: BLE001  (a malformed record must not crash the summary into silence)
            ev.X.append(f"{name}: the checker hit a malformed record ({type(exc).__name__}: {exc})")
    fetch = check_fetch(ev, root, plan)
    p4 = {}
    for d, name in STAGES:
        f = root / d / "p4.txt"
        p4[name] = (f.read_text().strip().splitlines() or ["?"])[-1][:80] if f.exists() else None
    if ev.B:
        verdict, rc = f"REALPROBE BLOCKER ({len(ev.B)}): stop the first check and go to Yannic", 1
    elif ev.X:   # exit 1 like a blocker: invalid evidence must stop the first check just as surely
        verdict, rc = f"REALPROBE INVALID EVIDENCE ({len(ev.X)}): treated as a BLOCKER; nothing here may be used; go to T3 and Yannic", 1
    elif ev.T3:
        verdict, rc = "REALPROBE FETCH FAILED CLOSED: real-weight questions not answered; stop and tell T3", 4
    elif ev.I:
        verdict, rc = f"REALPROBE NO BLOCKER IN WHAT RAN; INCOMPLETE ({len(ev.I)} items)", 3
    else:
        verdict, rc = "REALPROBE NO BLOCKER; COMPLETE", 0
    d = {"verdict": verdict, "exit": rc, "blockers": ev.B, "invalid": ev.X, "stop_tell_t3": ev.T3, "incomplete": ev.I, "reports": ev.R,
         "stages": states, "log_hits": hits, "fetch": fetch, "p4": p4, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "recs": {k: v for k, v in recs.items() if v}}
    (root / "SUMMARY.json").write_text(json.dumps({k: v for k, v in d.items() if k != "recs"}, indent=1, default=str))
    (root / "REPORT.md").write_text("\n".join(report(d)) + "\n")
    print(verdict)
    for tag, lst in (("BLOCKER", ev.B), ("INVALID", ev.X), ("TELL T3", ev.T3), ("INCOMPLETE", ev.I)):
        for b in lst[:30]:
            print(f"  {tag}", b)
    return rc


if __name__ == "__main__":
    sys.exit(main())
