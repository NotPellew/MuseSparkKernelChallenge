#!/usr/bin/env python3
"""Fixtures for box/ev1_mem_score.py (stdlib only): records shaped as box/ev1_mem.py writes them (ev2: the field set of
the REAL dry-run records in tests/fixtures/real_mem_*_dryrun_sm120.json, written by ev2's probe on this PC's GPU),
widened to the pre-registered 60 layers, 94 captures and an H200 device, laid out as box/run_ev1.sh does; each case
states the status it must get. record(arm) and score(records) are also what Sol's review probes call. The limit's
boundary: a torch true-peak delta of exactly 2,000,000,000 B is OVER, 1,999,999,999 B WITHIN; NVML rows are never judged.
  python3 -I -B serving/m0e_20261112_ev3/tests/fixtures_mem_score.py"""
import copy
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV1 = HERE.parent
spec = importlib.util.spec_from_file_location("ev1_mem_score", EV1 / "box/ev1_mem_score.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
RESULTS, FAILED = [], []
STOCK_LAYER, SC6_BANK, SCRATCH = 905_969_664, 880_803_840, 164_685_344   # Sol's REVIEW_final_sol.md B2 (MEASURED there)
NATIVE = 905_979_648            # one layer's natives as the real dry-run record holds them (MEASURED, the fixture)
DEVICE = {"name": "NVIDIA H200", "capability": [9, 0], "total": 150_754_820_096}   # 143,771 MiB (v23's batch_env, MEASURED)
CUDA_TOTAL = 150_121_545_728


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    if not cond:
        FAILED.append(name.split(" ", 1)[0])
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


TRANS = {"stock": 1_090_000_000, "patched": 3_900_000_000}   # one layer's hook transient over its start (v23: 4.82 GB peak)


def record(arm: str, trans: int = None) -> dict:
    """ev3: a CROSS-CONSISTENT record, built as box/ev1_mem.py's order of operations makes one (Sol's ev2 re-check B1):
    each per-layer reset starts at the current allocation, so a layer's peak is its start plus its transient; P2's peaks
    are the per-layer maxima and its allocation the last layer's; P2e keeps P2's allocation; P3 ends at its last capture
    and peaks above every capture; P4 starts from P3's."""
    r = copy.deepcopy(json.loads((HERE / f"fixtures/real_mem_{arm}_dryrun_sm120.json").read_text()))
    patched = arm == "patched"
    held = SC6_BANK if patched else STOCK_LAYER
    scratch = SCRATCH if patched else 0
    tr = TRANS[arm] if trans is None else trans
    p1 = 60 * NATIVE + 512
    after, prev, layers = [], p1, []
    for i, L in enumerate(M.LAYERS, 1):
        a = p1 - i * (NATIVE - held) + scratch
        layers.append({"layer": L, "seconds": 2.7, "fast": patched, "allocated_after": a, "peak_allocated": prev + tr,
                       "peak_reserved": prev + tr + 200_000_000, "held_bytes": held})
        after.append(a)
        prev = a
    p2_alloc = after[-1]
    p2_max = max(x["peak_allocated"] for x in layers)
    p2_maxr = max(x["peak_reserved"] for x in layers)
    p2e = p2_alloc
    caps = [{"phase": ph, "T": t, "allocated": p2e + 1_000_000_000 + 1_000_000 * k, "reserved": p2e + 6_000_000_000 + 2_000_000 * k}
            for k, (ph, t) in enumerate(M.CAPTURES)]
    p3a, p3r = caps[-1]["allocated"], caps[-1]["reserved"]
    vals = {  # phase: (allocated, reserved, max_allocated, max_reserved)
        "P0": (512, 2_097_152, 512, 2_097_152),
        "P1": (p1, p1 + 100_000_000, p1, p1 + 100_000_000),
        "P2": (p2_alloc, p2_maxr, p2_max, p2_maxr),
        "P2e": (p2e, p2e + 50_000_000, p2e, p2e + 50_000_000),
        "P3": (p3a, p3r, p3a + 3_500_000_000, p3r + 1),
        "P4": (p3a, p3r, p3a + 3_300_000_000, p3r + 1)}
    r.update(arm=arm, rank=0, layers_planned=M.LAYERS, layers_loaded=M.LAYERS, prefill_tokens=M.PREFILL, decode_tokens=M.DECODE,
             complete=True, stopped=None, device=dict(DEVICE), sglang_file=f"/tmp/m0e_tree_Ab12Cd/{arm}/python/sglang/__init__.py",
             finite={"all": True, "nonfinite": [], "checked": M.FINITE_CHECKS}, natives_per_layer=[NATIVE] * 60,
             natives_bytes=60 * NATIVE, layers_bytes_after_P2=60 * held, shared_scratch_bytes=scratch,
             fast_layers=60 if patched else 0, meter_source="nvml", sampler_interval_s=0.05, captured=caps, per_layer=layers)
    r.pop("error", None)
    if patched:
        r["switch_on"] = True
    for k in M.PHASES:
        a, rs, ma, mr = vals[k]
        r["phases"][k] = {"phase": k, "utc": "2026-11-12T12:00:00Z", "allocated": a, "reserved": rs, "max_allocated": ma,
                          "max_reserved": mr, "nvml_used_now": rs + 600_000_000, "nvml_sampled_max": mr + 700_000_000,
                          "nvml_sampled_min": 500_000_000, "nvml_samples": 0 if k in ("P0", "P2e") else 40,
                          "nvml_sample_errors": 0, "nvml_procs_max": 1, "mem_get_info_free": CUDA_TOTAL - rs - 700_000_000,
                          "mem_get_info_total": CUDA_TOTAL, "alloc_retries": 0, "ooms": 0}
    return r


def layout(td: Path, recs: dict, extra=None) -> Path:
    res = td / "res"
    for arm, rec in recs.items():
        d = res / "50_memory" / arm / "run"
        d.mkdir(parents=True)
        (d.parent / "cap").write_text("600\n")
        (d.parent / "exitcode").write_text("0\n")
        if rec is not None:
            (d / f"mem_{arm}.json").write_text(json.dumps(rec))
    if extra:
        extra(res)
    return res


def score(recs, extra=None) -> dict:
    with tempfile.TemporaryDirectory() as td:
        return M.score(layout(Path(td), recs, extra))


def main() -> int:
    s, p = record("stock"), record("patched")
    rep = score({"stock": s, "patched": p})
    check("M1 complete, reconciled records: COMPLETE, exit 0; the P2 torch true-peak delta (admission's 3.9-GB transient vs "
          "stock's 1.09 GB) OVER; NVML rows reported, never judged; persistent = 60 x (SC6 bank - stock layer) + the scratch",
          rep["status"] == "COMPLETE" and rep["exit"] == 0 and {"P2.max_allocated", "P2.max_reserved", "transient"} <= set(rep["over"])
          and not any(x.startswith("P2.nvml") for x in rep["over"])
          and all(r["judged"] == "SAMPLED (not judged)" for r in rep["table"] if r["kind"] == "NVML sampled")
          and rep["derived"]["persistent"]["delta"] == 60 * (SC6_BANK - STOCK_LAYER) + SCRATCH, (rep["over"], rep["reasons"][:3]))
    check("M1b B2 / B3 statements: non-torch true peaks INCOMPLETE, NVML 'sampled maxima', other ranks and outside-MoE UNKNOWN, "
          "no compliance claim in the headline",
          rep["peak_coverage"] == {"torch": "TRUE PEAKS (reset per phase)", "non_torch": "INCOMPLETE (no conservative bound)",
                                   "nvml": "SAMPLED MAXIMA (not peaks)"} and len(rep["not_covered"]) == 3
          and "UNKNOWN" in rep["not_covered"][1] and "UNKNOWN" in rep["not_covered"][2] and "no compliance claim" in rep["headline"]
          and "peak" not in rep["headline"].split("NVML:")[1].split(";")[0], rep["headline"])
    # boundary, through the per-layer records (ev3: P2's peak is reconciled with them): the transient sets the delta (the
    # patched arm's allocation peaks at layer 2, after the scratch, so its offset is read from a record, not assumed)
    off = record("patched", trans=0)["phases"]["P2"]["max_allocated"] - (s["phases"]["P2"]["max_allocated"] - TRANS["stock"])
    q = record("patched", trans=TRANS["stock"] + 2_000_000_000 - off)
    rep = score({"stock": s, "patched": q})
    row = next(r for r in rep["table"] if r["phase"] == "P2" and r["measure"] == "max_allocated")
    check("M2 boundary: a torch true-peak delta of exactly 2,000,000,000 B is OVER", row["judged"] == "OVER" and row["delta"] == 2_000_000_000
          and rep["status"] == "COMPLETE", (row, rep["reasons"][:2]))
    q = record("patched", trans=TRANS["stock"] + 2_000_000_000 - off - 1)
    rep = score({"stock": s, "patched": q})
    row = next(r for r in rep["table"] if r["phase"] == "P2" and r["measure"] == "max_allocated")
    check("M3 boundary: 1,999,999,999 B is WITHIN", row["judged"] == "WITHIN" and rep["status"] == "COMPLETE", row)
    q = copy.deepcopy(p)
    q["phases"]["P3"]["nvml_sampled_max"] += 9_000_000_000
    rep = score({"stock": s, "patched": q})
    check("M3b a +9 GB NVML sampled-max delta is reported, not judged and not listed OVER", rep["status"] == "COMPLETE"
          and not any("nvml" in x for x in rep["over"]), rep["over"])
    cases = []

    def case(label, recs=None, extra=None):
        cases.append((label, recs or {"stock": s, "patched": p}, extra))

    def mod(arm, f):
        r = copy.deepcopy(s if arm == "stock" else p)
        f(r)
        return {"stock": r, "patched": p} if arm == "stock" else {"stock": s, "patched": r}

    case("M4 the patched arm's exit code 4", extra=lambda r: (r / "50_memory/patched/exitcode").write_text("4\n"))
    case("M5 the patched record missing", {"stock": s, "patched": None})
    case("M6 the patched arm not complete", mod("patched", lambda r: r.update(complete=False, stopped="P3: budget")))
    case("M7 the stock arm loaded 59 layers", mod("stock", lambda r: r.update(layers_loaded=M.LAYERS[:-1])))
    case("M8 the patched arm imported sglang from the stock tree", mod("patched", lambda r: r.update(sglang_file="/tmp/x/stock/python/sglang/__init__.py")))
    case("M9 the switch was off in the patched arm", mod("patched", lambda r: r.update(switch_on=False)))
    case("M10 a nonfinite output", mod("stock", lambda r: r.update(finite={"all": False, "nonfinite": ["graph_prefill_16384"], "checked": 189})))
    case("M11 a phase missing", mod("patched", lambda r: r["phases"].pop("P3")))
    case("M12 different devices", mod("stock", lambda r: r.update(device={**DEVICE, "name": "NVIDIA H200 NVL"})))
    case("M13 50_memory/not_run", extra=lambda r: (r / "50_memory/not_run").write_text("x\n"))
    case("M14 the prefill sizes differ", mod("patched", lambda r: r.update(prefill_tokens=M.PREFILL[1:])))
    case("M15 a crash recorded", mod("patched", lambda r: r.update(error="RuntimeError: x")))
    case("M16 a measure is a bool, not an integer", mod("patched", lambda r: r["phases"]["P4"].update(nvml_sampled_max=True)))
    case("M17 a measure missing", mod("stock", lambda r: r["phases"]["P1"].pop("reserved")))
    case("M18 layers prepared out of order", mod("stock", lambda r: r["per_layer"].reverse()))
    case("M19 the record says the other arm", mod("stock", lambda r: r.update(arm="patched")))
    case("M20 rank 1, not the pre-registered rank 0", mod("patched", lambda r: r.update(rank=1)))
    case("M21 the stock arm skipped", extra=lambda r: (r / "50_memory/stock/skipped").write_text("x\n"))
    case("M22 an unreadable record", extra=lambda r: (r / "50_memory/stock/run/mem_stock.json").write_text("{not json"))
    # ev2 (Sol's ev1 QA B1): the records the scorer now reconciles
    case("M23 the capture inventories empty (Sol)", {"stock": {**s, "captured": []}, "patched": {**p, "captured": []}})
    case("M24 the device records absent (Sol)", {"stock": {k: v for k, v in s.items() if k != "device"},
                                                 "patched": {k: v for k, v in p.items() if k != "device"}})
    case("M25 the patched persistent-byte total missing (Sol)", mod("patched", lambda r: r.pop("layers_bytes_after_P2")))
    case("M26 an NVML sampled maximum below its current reading (Sol)", mod("patched", lambda r: r["phases"]["P2"].update(nvml_sampled_max=0)))
    case("M27 finite.all true with a nonfinite entry (Sol)", mod("patched", lambda r: r.update(finite={"all": True, "nonfinite": ["graph_prefill_16384"], "checked": 189})))
    case("M28 P3 null instead of an object (Sol: ev1 raised AttributeError)", mod("patched", lambda r: r["phases"].update(P3=None)))
    case("M29 the sampler's fallback source with no samples (Sol)", mod("stock", lambda r: [r.update(meter_source="torch.cuda.mem_get_info (pynvml unavailable: ImportError)")]
                                                                      + [v.update(nvml_samples=0, nvml_procs_max=-1) for v in r["phases"].values()]))
    case("M30 the patched tree's files are 297e54fd's (the overlay never applied)", mod("patched", lambda r: r.update(tree_files=M.expected_tree("stock"))))
    case("M31 a failed NVML sample in P2", mod("patched", lambda r: r["phases"]["P2"].update(nvml_sample_errors=1)))
    case("M32 the native bytes differ between the arms", mod("patched", lambda r: r.update(natives_per_layer=[NATIVE + 2] + [NATIVE] * 59, natives_bytes=60 * NATIVE + 2)))
    case("M33 a legacy 'nvml_max' key (a peak by name) in a phase", mod("stock", lambda r: r["phases"]["P4"].update(nvml_max=1)))
    case("M34 finite checks short by one (an eager warm-up unchecked)", mod("stock", lambda r: r.update(finite={"all": True, "nonfinite": [], "checked": 188})))
    # ev3 (Sol's ev2 re-check B1): aggregates contradicting the per-item records they summarise
    case("M35 Sol's flip: patched P2 peaks set to its current readings (per-layer peaks unchanged)",
         mod("patched", lambda r: r["phases"]["P2"].update(max_allocated=r["phases"]["P2"]["allocated"], max_reserved=r["phases"]["P2"]["reserved"])))
    case("M36 Sol's capture: one capture's allocation above P3's peak",
         mod("patched", lambda r: r["captured"][40].update(allocated=r["phases"]["P3"]["max_allocated"] + 4_000_000_000,
                                                           reserved=r["phases"]["P3"]["max_allocated"] + 4_000_000_001)))
    case("M37 Sol's extra: zero P2 torch memory despite the layers' live storages",
         mod("stock", lambda r: r["phases"]["P2"].update(allocated=0, reserved=0)))
    for label, recs, extra in cases:
        try:
            rep = score(recs, extra)
            ok, det = rep["status"] == "INCOMPLETE" and rep["exit"] == 3, rep["reasons"][:2]
        except Exception as exc:  # noqa: BLE001
            ok, det = False, f"CRASH {type(exc).__name__}: {exc}"
        check(f"{label}: INCOMPLETE, exit 3", ok, det)
    # ev3: the verdict only from reconciled records, and no other path to it
    flip = copy.deepcopy(p)
    flip["phases"]["P2"].update(max_allocated=flip["phases"]["P2"]["allocated"], max_reserved=flip["phases"]["P2"]["reserved"])
    rep = score({"stock": s, "patched": flip})
    js = {r["judged"] for r in rep["table"]} | {v.get("judged") for k, v in rep["derived"].items() if k in ("persistent", "transient", "graphs")}
    check("M38 an unreconciled record (Sol's flip) is judged nowhere: no WITHIN / OVER in any row or derived value, no OVER "
          "list, the headline says not judged", rep["status"] == "INCOMPLETE" and not rep["over"]
          and js == {"not judged (records INCOMPLETE)"} and "not judged (records INCOMPLETE)" in rep["headline"], sorted(map(str, js)))
    import subprocess
    with tempfile.TemporaryDirectory() as td:
        res = layout(Path(td), {"stock": s, "patched": flip})
        bad = [subprocess.run([sys.executable, "-I", "-B", str(EV1 / "box/ev1_mem_score.py"), "--results", str(res), "--write", *extra],
                              capture_output=True, text=True).returncode for extra in (["--limit", "1"], ["--status", "COMPLETE"], ["--table", "x"])]
        ok = subprocess.run([sys.executable, "-I", "-B", str(EV1 / "box/ev1_mem_score.py"), "--results", str(res), "--write"],
                            capture_output=True, text=True)
        written = json.loads((res / "memory_score.json").read_text())
    check("M39 the CLI takes no override (--limit / --status / --table refused, exit 2), and what it writes is the scorer's "
          "own INCOMPLETE score of these records (exit 3, no WITHIN / OVER)",
          bad == [2, 2, 2] and ok.returncode == 3 and written["status"] == "INCOMPLETE" and not written["over"]
          and all(r["judged"] == "not judged (records INCOMPLETE)" for r in written["table"]), (bad, ok.returncode))
    n = sum(RESULTS)
    print(f"EV1_MEM_SCORE_FIXTURES {n}/{len(RESULTS)} OK" + (f" failed={','.join(FAILED)}" if FAILED else ""))
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
