#!/usr/bin/env python3
"""Fixtures for box/mem_report.py, the v24 memory part's plain report (REPORT ONLY; PREREG_m0e.md section 0.M). CPU,
stdlib only, no torch, no GPU: fabricated raw records in the probe's layout (box/mem_probe.py), one temp results dir each.
Every case states the expected status; the boundaries of the three pre-registered lines are tested from both sides.
  python3 -I -B serving/m0e_20261113_v24/tests/fixtures_mem_report.py"""
import copy
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKT = HERE.parent
spec = importlib.util.spec_from_file_location("mem_report", PKT / "box/mem_report.py")
MR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MR)
MiB, GiB = 1 << 20, 1 << 30
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:300]}]" if detail else ""), flush=True)


def snap(phase, alloc, res, free):
    return {"phase": phase, "utc": "2026-11-13T00:00:00Z", "allocated": alloc, "reserved": res, "inactive_split_bytes": 0,
            "max_allocated": res, "max_reserved": res, "free": free, "total": 150_000 * MiB, "nvml_used": None}


def record(arm, stranded, sglang, hooks, layers=None, fast=None):
    layers = list(range(1, 13)) if layers is None else layers
    a0, f0 = 400 * MiB, 140_000 * MiB
    a2 = a0 + sglang - stranded   # P2e: what the tensors hold; reserved holds the stranded bytes on top
    s = {"P0": snap("P0", a0, a0, f0), "P1": snap("P1", a0 + 12 * 864 * MiB, a0 + 12 * 864 * MiB, f0 - 12 * 864 * MiB),
         "P2": snap("P2", a2, a2 + stranded + 64 * MiB, f0 - sglang - 64 * MiB), "P2e": snap("P2e", a2, a2 + stranded, f0 - sglang)}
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
STOCK_SG = 10_368 * MiB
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


def run(recs, raw=None):
    with tempfile.TemporaryDirectory() as td:
        write(Path(td), recs, raw)
        return MR.report(Path(td))


def case(name, want, mutate=None, raw=None, extra=None):
    recs = clean()
    if mutate:
        mutate(recs)
    rep = run(recs, raw)
    ok = rep["status"] == want and (extra is None or extra(rep))
    check(f"{name}: {want}", ok, {"status": rep["status"], "lines": rep["lines"], "reasons": rep["reasons"]})
    return rep


def set_snap(arm, phase, key, val):
    def f(r):
        r[arm]["snapshots"][phase][key] = val
    return f


def set_stranded(arm, b):
    def f(r):
        s = r[arm]["snapshots"]["P2e"]
        s["reserved"] = s["allocated"] + b
    return f


def set_sglang(arm, b):
    def f(r):
        s = r[arm]["snapshots"]
        s["P2e"]["free"] = s["P0"]["free"] - b
    return f


def set_hooks(arm, vals):
    def f(r):
        for x, v in zip(r[arm]["per_layer"], vals):
            x["hook_s"] = v
    return f


def set_layers(arm, layers):
    def f(r):
        r[arm] = record(arm, 20 * MiB if arm != "v2c" else EXP_V2C, r[arm]["snapshots"]["P0"]["free"] - r[arm]["snapshots"]["P2e"]["free"],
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
            p = subprocess.run([sys.executable, "-I", "-B", str(PKT / "box/mem_report.py"), "--results", str(res), "--write"],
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
        rcs = [subprocess.run([sys.executable, "-I", "-B", str(PKT / "box/mem_report.py"), *args], capture_output=True).returncode
               for args in (["--results", str(td / "pass"), "--out", str(td / "busy")], ["--results", str(td / "nonexistent"), "--write"],
                            ["--results", str(td / "pass"), "--out", str(td / "pass/60_memory/sub")])]
        check("C2 usage refusals exit 2: --out not empty, --results not a directory, --out inside the results", rcs == [2, 2, 2], rcs)
    n = sum(RESULTS)
    print(f"M0E_MEM_REPORT_FIXTURES {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
