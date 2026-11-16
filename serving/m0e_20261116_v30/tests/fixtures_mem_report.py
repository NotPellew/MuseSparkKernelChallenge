#!/usr/bin/env python3
"""Fixtures for box/mem_report.py, the v24 memory part's plain report (REPORT ONLY; PREREG_m0e.md section 0.M). CPU,
stdlib only, no torch, no GPU: fabricated raw records in the probe's layout (box/mem_probe.py), one temp results dir each.
Every case states the expected status; the boundaries of the three pre-registered lines are tested from both sides.
v25 (Sol's v24 QA, B1): the fabricated snapshots are consistent in the sense box/mem_report.py now checks (each snapshot
in itself and against the arm's other phases), the bound setters rebuild consistent snapshots, and K1-K24 break one
consistency rule each (INCOMPLETE, never PASS or FAIL). M23-M25 are Sol's three controls: PASS on v24's report,
INCOMPLETE on v25's (the runner's fail-first control runs this file on v24's report, M0E_MEM_REPORT_PATH).
v27 (Fable's v25 design call, section 7): SOLM1-SOLM4 are Sol's four v25 controls (PASS on v26's report: the runner's
fail-first control); E1 / E2 must make each INCOMPLETE. K0d / D1 / D2 show E2's edge and the diagnostics' scope.
  python3 -I -B serving/m0e_20261116_v30/tests/fixtures_mem_report.py"""
import copy
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKT = HERE.parent
MR_PATH = Path(os.environ.get("M0E_MEM_REPORT_PATH") or PKT / "box/mem_report.py")   # the runner's fail-first: v24's
spec = importlib.util.spec_from_file_location("mem_report", MR_PATH)
MR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MR)
MiB, GiB = 1 << 20, 1 << 30
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:300]}]" if detail else ""), flush=True)


TOTAL = 150_000 * MiB
SLICES = 864 * MiB   # one layer's rank-0 slices in the sealed plan (905,969,664 B: 512 + 64 + 256 + 32 MiB)


def snap(phase, alloc, res, free, inactive, max_a, max_r):
    return {"phase": phase, "utc": "2026-11-13T00:00:00Z", "allocated": alloc, "reserved": res, "inactive_split_bytes": inactive,
            "max_allocated": max_a, "max_reserved": max_r, "free": free, "total": TOTAL, "nvml_used": TOTAL - free,
            "nvml_total": TOTAL}   # v27: the probe records NVML's own total (a diagnostic)


def snapshots(n_layers, stranded, sglang):
    """Four snapshots consistent in every sense mem_report checks, with the given stranded bytes (P2e reserved - allocated)
    and SGLang number (P0 free - P2e free). cuBLAS 40 MiB live at P0, 100 MiB of context growth while loading."""
    a0, r0, f0, ctx = 40 * MiB, 42 * MiB, 140_000 * MiB, 100 * MiB
    a1 = a0 + n_layers * SLICES
    r1 = a1 + 2 * MiB
    f1 = f0 - (r1 - r0) - ctx
    r2e = r0 + sglang - ctx
    a2 = r2e - stranded
    r2, f2e = r2e + 64 * MiB, f0 - sglang
    ma2, mr2 = max(a1, a2) + 512 * MiB, max(r1, r2) + 512 * MiB
    return {"P0": snap("P0", a0, r0, f0, 0, 64 * MiB, 64 * MiB), "P1": snap("P1", a1, r1, f1, 0, a1, r1),
            "P2": snap("P2", a2, r2, f2e - 64 * MiB, stranded + 64 * MiB, ma2, mr2),
            "P2e": snap("P2e", a2, r2e, f2e, stranded, ma2, mr2)}


def record(arm, stranded, sglang, hooks, layers=None, fast=None):
    layers = list(range(1, 13)) if layers is None else layers
    s = snapshots(len(layers), stranded, sglang)
    fast = [arm != "stock"] * len(layers) if fast is None else fast
    r = {"stage": f"mem_{arm}", "arm": arm, "rank": 0, "layers_planned": list(layers), "layers_loaded": list(layers),
         "snapshots": s, "per_layer": [{"layer": L, "hook_s": h, "fast": f, "defines": list(SC6_DEFS) if f else None}
                                       for L, h, f in zip(layers, hooks, fast)],
         "stopped": None, "torch_version": "2.14.1+cu130", "pytorch_cuda_alloc_conf": None, "cublas_prewarmed": True,
         "tree_files": MR.expected_tree(arm), "ended_utc": "2026-11-13T00:01:00Z"}
    if arm != "stock":
        r["switch_on"] = True
    return r


SC6_DEFS = ("-DWGS_PRMT_SCALES=1", "-DWGS_SC6_SCALES=1")
STOCK_SG = 10_600 * MiB
EXP_V2C = 11 * 232 * MiB + 99 * MiB     # 2,651 MiB for N = 12


def clean():
    return {"stock": record("stock", 20 * MiB, STOCK_SG, [0.8] * 12),
            "v2c": record("v2c", EXP_V2C, STOCK_SG - 12 * 24 * MiB + 157 * MiB + EXP_V2C, [4.0] * 12),
            "v2d": record("v2d", 20 * MiB, STOCK_SG - 12 * 24 * MiB + 157 * MiB, [4.2] * 12)}


def write(td: Path, recs: dict, raw: dict = None):
    for arm, r in recs.items():
        d = td / "60_memory" / arm / "run"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"mem_{arm}.json").write_text(raw[arm] if raw and arm in raw else json.dumps(r))


def run(recs, raw=None, **kw):
    with tempfile.TemporaryDirectory() as td:
        write(Path(td), recs, raw)
        return MR.report(Path(td), **kw)


def case(name, want, mutate=None, raw=None, extra=None, **kw):
    recs = clean()
    if mutate:
        mutate(recs)
    try:
        rep = run(recs, raw, **kw)
    except Exception as exc:  # noqa: BLE001 - a crash is a failed case (e.g. an older report without an argument)
        check(f"{name}: {want}", False, f"crash {type(exc).__name__}: {exc}")
        return {"status": "CRASH", "lines": [], "reasons": [], "counts": {}, "counts_line": "", "arms": {}}
    ok = rep["status"] == want and (extra is None or extra(rep))
    check(f"{name}: {want}", ok, {"status": rep["status"], "lines": rep["lines"], "reasons": rep["reasons"]})
    return rep


def set_snap(arm, phase, key, val):
    def f(r):
        r[arm]["snapshots"][phase][key] = val
    return f


def current(r, arm):
    s = r[arm]["snapshots"]
    return s["P2e"]["reserved"] - s["P2e"]["allocated"], s["P0"]["free"] - s["P2e"]["free"]


def set_stranded(arm, b):
    """v25: rebuild the arm's snapshots consistently with the new stranded bytes (its SGLang number kept)."""
    def f(r):
        r[arm]["snapshots"] = snapshots(len(r[arm]["layers_planned"]), b, current(r, arm)[1])
    return f


def set_sglang(arm, b):
    """v25: rebuild the arm's snapshots consistently with the new SGLang number (its stranded bytes kept)."""
    def f(r):
        r[arm]["snapshots"] = snapshots(len(r[arm]["layers_planned"]), current(r, arm)[0], b)
    return f


def set_hooks(arm, vals):
    def f(r):
        for x, v in zip(r[arm]["per_layer"], vals):
            x["hook_s"] = v
    return f


def set_layers(arm, layers):
    def f(r):
        r[arm] = record(arm, current(r, arm)[0], current(r, arm)[1],
                        [x["hook_s"] for x in r[arm]["per_layer"]][:1] * len(layers), layers=layers)
    return f


def main() -> int:
    rep = case("M0 clean: v2c strands (N-1) x 232 + 99 MiB, v2d at stock - N x 24 + 157 MiB, hooks 4.2 vs 4.0 s", "PASS",
               extra=lambda r: len(r["lines"]) == 3 and not r["reasons"] and r["exit"] == 0)
    check("M0c the fast / stock / SC6 layer counts per arm are in the report (Opus N2; report only): stock 0/12/0, v2c "
          "12/0/12, v2d 12/0/12, and in its counts line", rep["counts"] == {"stock": {"fast": 0, "stock": 12, "sc6": 0, "other": 0},
                                                                       "v2c": {"fast": 12, "stock": 0, "sc6": 12, "other": 0},
                                                                       "v2d": {"fast": 12, "stock": 0, "sc6": 12, "other": 0}}
          and rep["counts_line"].startswith("layers fast / stock / SC6 (report only): stock 0 / 12 / 0; v2c 12 / 0 / 12; v2d 12 / 0 / 12"),
          (rep["counts"], rep["counts_line"]))
    sg = rep["arms"]
    check("M0b the derived values come from the raw snapshots: stranded = P2e.reserved - P2e.allocated, sglang = P0.free - "
          "P2e.free, hook = the median", sg["v2c"]["stranded"] == EXP_V2C and sg["stock"]["sglang"] == STOCK_SG
          and sg["v2d"]["hook"] == 4.2 and sg["v2c"]["N"] == 12, {a: (v["stranded"], v["sglang"], v["hook"]) for a, v in sg.items()})
    # line 1, both sides of +-10 %
    for f, want in ((1.099, "PASS"), (1.101, "INCOMPLETE"), (0.901, "PASS"), (0.899, "INCOMPLETE"), (0.0, "INCOMPLETE")):
        case(f"M1 v2c stranded {f:.3f} x the prediction (line 1)", want, set_stranded("v2c", int(EXP_V2C * f)))
    # line 2a, the 0.25 GiB on SGLang's number; line 2b, the 0.25 GiB on stranded bytes
    case("M2a v2d SGLang's number = stock's + 0.25 GiB exactly", "PASS", set_sglang("v2d", STOCK_SG + GiB // 4))
    case("M2b v2d SGLang's number = stock's + 0.25 GiB + 1 B", "FAIL", set_sglang("v2d", STOCK_SG + GiB // 4 + 1))
    case("M2c v2d stranded = stock's + 0.25 GiB exactly", "PASS", set_stranded("v2d", 20 * MiB + GiB // 4))
    case("M2d v2d stranded = stock's + 0.25 GiB + 1 B (SGLang's number in bounds)", "FAIL", set_stranded("v2d", 20 * MiB + GiB // 4 + 1))
    case("M2e v2d = v2c (the fix absent): line 2 over", "FAIL",
         lambda r: r.update(v2d=dict(copy.deepcopy(r["v2c"]), arm="v2d", stage="mem_v2d", tree_files=MR.expected_tree("v2d"))))
    # line 3, both sides of 1.15
    lim = 1.15 * 4.0
    case("M3a v2d median hook = 1.15 x v2c's exactly", "PASS", set_hooks("v2d", [lim] * 12))
    case("M3b v2d median hook just above 1.15 x v2c's", "FAIL", set_hooks("v2d", [math.nextafter(lim, 9.0)] * 12))
    case("M3c the median, not the mean: one slow v2d layer (60 s, a build) does not decide", "PASS",
         set_hooks("v2d", [60.0] + [4.2] * 11))
    case("M3d seven of twelve v2d layers slow: the median does decide", "FAIL", set_hooks("v2d", [6.0] * 7 + [4.2] * 5))
    # unusable records: never PASS, never FAIL
    case("M4a the v2d record is missing", "INCOMPLETE", lambda r: r.pop("v2d"))
    case("M4b the stock record is missing", "INCOMPLETE", lambda r: r.pop("stock"))
    case("M5a v2c crashed (error recorded)", "INCOMPLETE", lambda r: r["v2c"].update(error="RuntimeError: boom"))
    case("M5b v2d stopped at its budget", "INCOMPLETE", lambda r: r["v2d"].update(stopped="P2: budget passed before layer 9"))
    case("M6 v2d without cuBLAS pre-created", "INCOMPLETE", lambda r: r["v2d"].update(cublas_prewarmed=False))
    case("M7a v2d P2e free is a float", "INCOMPLETE", set_snap("v2d", "P2e", "free", 1.5e11))
    case("M7b stock P0 is missing", "INCOMPLETE", lambda r: r["stock"]["snapshots"].pop("P0"))
    case("M7c v2c P2e reserved is a bool", "INCOMPLETE", set_snap("v2c", "P2e", "reserved", True))
    case("M7d v2d P1 allocated is null (P1 is not in a line, but every snapshot must be complete)", "INCOMPLETE",
         set_snap("v2d", "P1", "allocated", None))
    case("M8 eleven layers in every arm (N < 12)", "INCOMPLETE",
         lambda r: [set_layers(a, list(range(1, 12)))(r) for a in ("stock", "v2c", "v2d")])
    case("M9 v2d layers not consecutive (1-11, 13)", "INCOMPLETE", set_layers("v2d", list(range(1, 12)) + [13]))
    case("M9b a layer id `true` in all three v2d lists (equal to 1 in Python; found by tests/mutation_mem_report.py)", "INCOMPLETE",
         lambda r: (r["v2d"]["per_layer"][0].update(layer=True), r["v2d"]["layers_loaded"].__setitem__(0, True),
                    r["v2d"]["layers_planned"].__setitem__(0, True)))
    case("M10 v2d loaded layers differ from the prepared ones", "INCOMPLETE", lambda r: r["v2d"].update(layers_loaded=list(range(1, 12))))
    case("M10b v2c planned layers differ from the prepared ones", "INCOMPLETE", lambda r: r["v2c"].update(layers_planned=list(range(1, 14))))
    case("M11 v2d prepared layers 2-13, the others 1-12", "INCOMPLETE", set_layers("v2d", list(range(2, 14))))
    case("M12a the v2d record imported v2c's tree", "INCOMPLETE", lambda r: r["v2d"].update(tree_files=MR.expected_tree("v2c")))
    case("M12b the stock record imported the v2d tree", "INCOMPLETE", lambda r: r["stock"].update(tree_files=MR.expected_tree("v2d")))
    case("M12c one of v2c's 14 files has another md5", "INCOMPLETE",
         lambda r: r["v2c"]["tree_files"].update({next(iter(r["v2c"]["tree_files"])): "0" * 32}))
    case("M12d the stock record lacks the tree record", "INCOMPLETE", lambda r: r["stock"].pop("tree_files"))
    case("M13 the v2d switch was off", "INCOMPLETE", lambda r: r["v2d"].update(switch_on=False))
    case("M13b no switch record in v2c", "INCOMPLETE", lambda r: r["v2c"].pop("switch_on"))
    case("M14a a negative v2d hook time", "INCOMPLETE", set_hooks("v2d", [-1.0] + [4.2] * 11))
    case("M14b a NaN v2c hook time", "INCOMPLETE", set_hooks("v2c", [float("nan")] + [4.0] * 11))
    case("M14c an infinite v2c hook time (would make line 3 trivially true)", "INCOMPLETE", set_hooks("v2c", [float("inf")] * 12))
    case("M14d a missing hook time", "INCOMPLETE", lambda r: r["stock"]["per_layer"][3].pop("hook_s"))
    case("M15 the v2d file holds the v2c record", "INCOMPLETE", lambda r: r["v2d"].update(arm="v2c"))
    case("M16a the v2c file is not JSON", "INCOMPLETE", raw={"v2c": "{not json"})
    case("M16b the v2d file is a JSON list", "INCOMPLETE", raw={"v2d": "[1, 2]"})
    case("M17 a derived summary planted in the record is not read: a line-2 FAIL with 'status: PASS' and 'stranded: 0'",
         "FAIL", lambda r: (set_sglang("v2d", STOCK_SG + GiB)(r), r["v2d"].update(status="PASS", stranded=0, sglang=0)))
    case("M18a one v2d layer fell back to stock Marlin (v2d would look like stock: line 2 for the wrong reason)", "INCOMPLETE",
         lambda r: r["v2d"]["per_layer"][5].update(fast=False))
    case("M18b every v2d layer fell back and v2d's memory equals stock's", "INCOMPLETE",
         lambda r: (r["v2d"].update(per_layer=[dict(x, fast=False) for x in r["v2d"]["per_layer"]]),
                    set_sglang("v2d", STOCK_SG)(r), set_stranded("v2d", 20 * MiB)(r)))
    case("M18e the counts stay visible on the unusable arm: one v2d layer on stock Marlin shows v2d 11 / 1 / 11", "INCOMPLETE",
         lambda r: r["v2d"]["per_layer"][5].update(fast=False, defines=None),
         extra=lambda rep: rep["counts"]["v2d"] == {"fast": 11, "stock": 1, "sc6": 11, "other": 0} and "v2d 11 / 1 / 11" in rep["counts_line"])
    case("M18c a stock layer reports the fast path", "INCOMPLETE", lambda r: r["stock"]["per_layer"][0].update(fast=True))
    case("M18d a v2c layer has no fast record", "INCOMPLETE", lambda r: r["v2c"]["per_layer"][0].pop("fast"))
    case("M19 v2c not shown AND v2d over: INCOMPLETE wins", "INCOMPLETE",
         lambda r: (set_stranded("v2c", 100 * MiB)(r), set_sglang("v2d", STOCK_SG + GiB)(r)))
    case("M20 lines 1 and 2 hold, line 3 fails", "FAIL", set_hooks("v2d", [5.0] * 12))
    case("M21 two v2d layers fast but not SC6: the status is unchanged (the counts are report only), v2d shows 12 / 0 / 10", "PASS",
         lambda r: [r["v2d"]["per_layer"][i].update(defines=["-DWGS_PRMT_SCALES=1"]) for i in (2, 7)],
         extra=lambda rep: rep["counts"]["v2d"] == {"fast": 12, "stock": 0, "sc6": 10, "other": 0})
    case("M22 malformed defines (a string holding the SC6 define, a number): no crash, not counted as SC6", "PASS",
         lambda r: (r["v2c"]["per_layer"][0].update(defines="-DWGS_SC6_SCALES=1"), r["v2c"]["per_layer"][1].update(defines=7)),
         extra=lambda rep: rep["counts"]["v2c"]["sc6"] == 10)
    # ---- v25: Sol's three B1 controls (fail-first: PASS on v24's report, INCOMPLETE here)
    over_2b = set_stranded("v2d", 20 * MiB + GiB)
    case("M23a Sol's B1 baseline: v2d stranded = stock's + 1 GiB", "FAIL", over_2b)
    case("M23 Sol's B1: the same with v2d P2e reserved zeroed (stranded would read -11 GB)", "INCOMPLETE",
         lambda r: (over_2b(r), set_snap("v2d", "P2e", "reserved", 0)(r)))
    over_2a = set_sglang("v2d", STOCK_SG + GiB)
    case("M24a baseline: v2d SGLang number = stock's + 1 GiB", "FAIL", over_2a)
    case("M24 Sol's B1: the same with v2d P2e free = 10**15, above the device total", "INCOMPLETE",
         lambda r: (over_2a(r), set_snap("v2d", "P2e", "free", 10**15)(r)))
    case("M25 Sol's B1: P1 allocated = reserved = 0 in every arm, though twelve real layers are loaded", "INCOMPLETE",
         lambda r: [(set_snap(a, "P1", "allocated", 0)(r), set_snap(a, "P1", "reserved", 0)(r)) for a in ("stock", "v2c", "v2d")])
    # ---- v25: each consistency rule broken once, on the clean PASS record: INCOMPLETE
    def bump(arm, phase, key, by):
        return lambda r: r[arm]["snapshots"][phase].__setitem__(key, r[arm]["snapshots"][phase][key] + by)
    P = lambda arm, ph, k: (lambda r: r[arm]["snapshots"][ph][k])  # noqa: E731
    K = [
        ("K1 v2c P1 allocated above its reserved", bump("v2c", "P1", "allocated", 3 * MiB)),
        ("K2 v2d P2e free above the device total", lambda r: set_snap("v2d", "P2e", "free", TOTAL + 1)(r)),
        ("K3 stock P2 reserved above total - free", bump("stock", "P2", "reserved", 200_000 * MiB)),
        ("K4 v2d P2e max_reserved below its reserved", lambda r: set_snap("v2d", "P2e", "max_reserved", P("v2d", "P2e", "reserved")(r) - 1)(r)),
        ("K5 v2c P1 max_allocated below its allocated", lambda r: set_snap("v2c", "P1", "max_allocated", P("v2c", "P1", "allocated")(r) - 1)(r)),
        ("K6 stock P0 peak allocated above peak reserved", bump("stock", "P0", "max_allocated", 1 * GiB)),
        ("K7 v2c P2e inactive_split_bytes above reserved - allocated", bump("v2c", "P2e", "inactive_split_bytes", 1)),
        ("K8 v2d P2e inactive_split_bytes -1 (the stat missing in memory_stats)", lambda r: set_snap("v2d", "P2e", "inactive_split_bytes", -1)(r)),
        ("K9 v2d P1 nvml_used below its reserved", lambda r: set_snap("v2d", "P1", "nvml_used", P("v2d", "P1", "reserved")(r) - 1)(r)),
        ("K10 the nvml_used key missing in stock P0", lambda r: r["stock"]["snapshots"]["P0"].pop("nvml_used")),
        ("K11 v2c P2 total differs from its other snapshots", bump("v2c", "P2", "total", 2 * MiB)),
        ("K12 v2d max_reserved decreases P1 -> P2", lambda r: (set_snap("v2d", "P2", "max_reserved", P("v2d", "P1", "max_reserved")(r) - 1)(r),
                                                            set_snap("v2d", "P2", "max_allocated", P("v2d", "P2", "allocated")(r))(r))),
        ("K13 stock P0 allocated 0 (cuBLAS's workspace is live from before P0)", lambda r: set_snap("stock", "P0", "allocated", 0)(r)),
        ("K14 v2c residency one byte short: P1 - P0 allocated = 12 layers' slices - 1", bump("v2c", "P0", "allocated", 1)),
        ("K15 v2d recorded as rank 1 (the sealed plan has rank 0 only)", lambda r: r["v2d"].update(rank=1)),
        ("K16 stock free + reserved grew P0 -> P1 (memory outside the allocator shrank by 200 MiB)", bump("stock", "P1", "free", 200 * MiB)),
        ("K16b v2d free + reserved grew P1 -> P2 by 33 MiB (above the 32-MiB tolerance)",
         lambda r: (bump("v2d", "P2", "free", 33 * MiB)(r), bump("v2d", "P2e", "free", 33 * MiB)(r))),
        ("K17 v2d P2e allocated differs from P2's", bump("v2d", "P2e", "allocated", -2 * MiB)),
        ("K18 v2c P2e reserved above P2's (empty_cache cannot grow it)", lambda r: (set_snap("v2c", "P2e", "reserved", P("v2c", "P2", "reserved")(r) + 2 * MiB)(r),
                                                                                set_snap("v2c", "P2e", "inactive_split_bytes", 0)(r))),
        ("K19 stock P2e free below P2's", lambda r: set_snap("stock", "P2e", "free", P("stock", "P2", "free")(r) - 1)(r)),
        ("K20 the arms report different device totals (each consistent in itself)",
         lambda r: [set_snap("v2d", ph, "total", TOTAL + 2 * MiB)(r) for ph in ("P0", "P1", "P2", "P2e")]),
        ("K21 v2c P2 reserved negative", lambda r: set_snap("v2c", "P2", "reserved", -1)(r)),
        ("K22 v2d P0 total 0", lambda r: [set_snap("v2d", ph, "total", 0)(r) for ph in ("P0", "P1", "P2", "P2e")]),
        ("K23 stock P2e allocated above reserved (a swap of the two)",
         lambda r: (lambda s: s.update(allocated=s["reserved"], reserved=s["allocated"]))(r["stock"]["snapshots"]["P2e"])),
        ("K24 v2c P1 nvml_used a string", lambda r: set_snap("v2c", "P1", "nvml_used", "12 GiB")(r)),
    ]
    for name, mut in K:
        case(name, "INCOMPLETE", mut)
    case("K0a residency exactly the 12 layers' slices (P1 - P0 = 12 x 864 MiB): the bound is >=", "PASS",
         extra=lambda rep: True)
    case("K0c 31 MiB of driver noise P1 -> P2 is within the 32-MiB tolerance", "PASS",
         lambda r: (bump("v2d", "P2", "free", 31 * MiB)(r), bump("v2d", "P2e", "free", 31 * MiB)(r),
                    [set_snap("v2d", ph, "nvml_used", None)(r) for ph in ("P2", "P2e")]))
    case("K0b nvml_used null (pynvml missing) is allowed", "PASS",
         lambda r: [set_snap(a, ph, "nvml_used", None)(r) for a in ("stock", "v2c", "v2d") for ph in ("P0", "P1", "P2", "P2e")])
    with tempfile.TemporaryDirectory() as td:
        case("K25 the sealed plan unreadable", "INCOMPLETE", plan=Path(td) / "absent.json")
    # v27: E1 / E2 (Fable's v25 design call, section 7) on Sol's four v25 controls, then their edges and the diagnostics' scope
    P2e = lambda k: (lambda r: r["v2d"]["snapshots"]["P2e"][k])  # noqa: E731
    case("SOLM1 Sol's v25 B1: v2d P2e max_reserved and nvml_used swapped", "INCOMPLETE",
         lambda r: (lambda a, b: (set_snap("v2d", "P2e", "max_reserved", b)(r), set_snap("v2d", "P2e", "nvml_used", a)(r)))(
             P2e("max_reserved")(r), P2e("nvml_used")(r)))
    case("SOLM2 Sol's v25 B1: v2d P2e max_allocated + 1 B", "INCOMPLETE", lambda r: bump("v2d", "P2e", "max_allocated", 1)(r))
    case("SOLM3 Sol's v25 / v26 B1 / B4: v2d P2e max_reserved + 1 B", "INCOMPLETE", lambda r: bump("v2d", "P2e", "max_reserved", 1)(r))
    case("SOLM4 Sol's v25 / v26 B1 / B4: v2d P2e max_reserved = 10**15, above the device total", "INCOMPLETE",
         set_snap("v2d", "P2e", "max_reserved", 10**15))
    case("E2a v2c P1 max_reserved above the total in P1 only (peaks then decrease too)", "INCOMPLETE",
         set_snap("v2c", "P1", "max_reserved", TOTAL + 1))
    case("K0d E2's edge: stock's peak reserved equal to the total from P1 on (<=): PASS", "PASS",
         lambda r: [set_snap("stock", ph, "max_reserved", TOTAL)(r) for ph in ("P1", "P2", "P2e")])
    case("D1 nvml_total = 10**15 in every snapshot (a diagnostic, not certified): the status is unchanged", "PASS",
         lambda r: [set_snap(a, ph, "nvml_total", 10**15)(r) for a in ("stock", "v2c", "v2d") for ph in ("P0", "P1", "P2", "P2e")])
    case("D2 nvml_total missing or null (pynvml missing, or a v26 record): the status is unchanged", "PASS",
         lambda r: ([r["stock"]["snapshots"][ph].pop("nvml_total") for ph in ("P0", "P1")], set_snap("v2c", "P2", "nvml_total", None)(r)))
    # the CLI: the files it writes, its exit codes, its refusals (the launcher records the code and goes on)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        outs = {}
        for name, mut in (("pass", None), ("fail", set_hooks("v2d", [5.0] * 12)), ("inc", lambda r: r.pop("v2c"))):
            res = td / name
            recs = clean()
            if mut:
                mut(recs)
            write(res, recs)
            p = subprocess.run([sys.executable, "-I", "-B", str(MR_PATH), "--results", str(res), "--write"],
                               capture_output=True, text=True)
            md = (res / "60_memory/MEMORY.md").read_text() if (res / "60_memory/MEMORY.md").exists() else ""
            js = json.loads((res / "60_memory/memory_report.json").read_text()) if (res / "60_memory/memory_report.json").exists() else {}
            outs[name] = (p.returncode, p.stdout.splitlines()[:1], "**Memory: " in md, js.get("status"),
                          "- layers fast / stock / SC6 (report only): stock 0 / 12 / 0" in md)
        check("C1 --write: PASS exit 0, FAIL exit 1, INCOMPLETE exit 3; MEMORY.md and memory_report.json written; the first "
              "line names the status", outs["pass"][0] == 0 and outs["fail"][0] == 1 and outs["inc"][0] == 3
              and all(o[2] for o in outs.values()) and [o[3] for o in outs.values()] == ["PASS", "FAIL", "INCOMPLETE"]
              and outs["pass"][1] == ["M0E MEMORY (report only): PASS"] and outs["pass"][4], outs)
        (td / "busy").mkdir()
        (td / "busy/x").write_text("x")
        rcs = [subprocess.run([sys.executable, "-I", "-B", str(MR_PATH), *args], capture_output=True).returncode
               for args in (["--results", str(td / "pass"), "--out", str(td / "busy")], ["--results", str(td / "nonexistent"), "--write"],
                            ["--results", str(td / "pass"), "--out", str(td / "pass/60_memory/sub")])]
        check("C2 usage refusals exit 2: --out not empty, --results not a directory, --out inside the results", rcs == [2, 2, 2], rcs)
        md = (td / "pass/60_memory/MEMORY.md").read_text() if (td / "pass/60_memory/MEMORY.md").exists() else ""
        check("C3 MEMORY.md prints the diagnostics (peaks, inactive split bytes, NVML used and total) per arm and snapshot, "
              "marked not certified", "printed, not certified" in md and f"| v2d | P2e | " in md and str(TOTAL) in md
              and md.count("| P0 |") == 3, md[-600:])
    n = sum(RESULTS)
    print(f"M0E_MEM_REPORT_FIXTURES {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
