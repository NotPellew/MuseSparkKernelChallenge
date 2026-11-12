#!/usr/bin/env python3
"""Fixtures for box/ev1_mem_score.py (stdlib only): records shaped as box/ev1_mem.py writes them (the field set of the REAL
dry-run records in tests/fixtures/real_mem_*_dryrun_sm120.json, widened to the pre-registered 60 layers and sizes), laid
out as box/run_ev1.sh does; each case states the status it must get. The limit's boundary: a delta of exactly
2,000,000,000 B is OVER, 1,999,999,999 B WITHIN.
  python3 -I -B serving/m0e_20261112_ev1/tests/fixtures_mem_score.py"""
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


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    if not cond:
        FAILED.append(name.split(" ", 1)[0])
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def record(arm: str) -> dict:
    r = copy.deepcopy(json.loads((HERE / f"fixtures/real_mem_{arm}_dryrun_sm120.json").read_text()))
    r.update(arm=arm, rank=0, layers_planned=M.LAYERS, layers_loaded=M.LAYERS, prefill_tokens=M.PREFILL, decode_tokens=M.DECODE,
             complete=True, stopped=None, finite={"all": True, "nonfinite": []},
             sglang_file=f"/tmp/m0e_tree_Ab12Cd/{arm}/python/sglang/__init__.py")
    r.pop("error", None)
    held = SC6_BANK if arm == "patched" else STOCK_LAYER
    r["per_layer"] = [{"layer": L, "seconds": 2.7, "fast": arm == "patched", "allocated_after": 0, "peak_allocated": 0,
                       "peak_reserved": 0, "held_bytes": held} for L in M.LAYERS]
    r["natives_bytes"] = 60 * (STOCK_LAYER + 9984)
    r["layers_bytes_after_P2"] = 60 * held
    r["shared_scratch_bytes"] = SCRATCH if arm == "patched" else 0
    base = 60 * STOCK_LAYER
    ph = {"P0": 0, "P1": base, "P2": 60 * held + (SCRATCH if arm == "patched" else 0)}
    peaks = {"P2": base + (4_822_666_240 if arm == "patched" else 1_090_000_000)}
    for k in M.PHASES:
        a = ph.get(k, ph["P2"])
        r["phases"][k] = {**r["phases"].get("P0", {}), "phase": k, "allocated": a, "reserved": a + 100_000_000,
                          "max_allocated": peaks.get(k, a), "max_reserved": peaks.get(k, a) + 200_000_000,
                          "nvml_used_now": a + 600_000_000, "nvml_max": peaks.get(k, a) + 700_000_000}
    if arm == "patched":
        r["switch_on"] = True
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
    over = rep["over"]
    check("M1 complete records: COMPLETE, exit 0; P2's peak delta (the admission transient, 4.82 GB vs stock's 1.09 GB) is "
          "OVER, every other measure WITHIN; persistent = 60 x (SC6 bank - stock layer) + the shared scratch",
          rep["status"] == "COMPLETE" and rep["exit"] == 0 and set(over) >= {"P2.max_allocated", "P2.max_reserved", "P2.nvml_max", "transient"}
          and rep["derived"]["persistent"]["delta"] == 60 * (SC6_BANK - STOCK_LAYER) + SCRATCH
          and all(r["judged"] for r in rep["table"]), (over, rep["derived"]["persistent"]))
    q = copy.deepcopy(p)
    q["phases"]["P2"]["max_allocated"] = s["phases"]["P2"]["max_allocated"] + 2_000_000_000
    rep = score({"stock": s, "patched": q})
    row = next(r for r in rep["table"] if r["phase"] == "P2" and r["measure"] == "max_allocated")
    check("M2 boundary: a delta of exactly 2,000,000,000 B is OVER", row["judged"] == "OVER" and row["delta"] == 2_000_000_000, row)
    q["phases"]["P2"]["max_allocated"] -= 1
    rep = score({"stock": s, "patched": q})
    row = next(r for r in rep["table"] if r["phase"] == "P2" and r["measure"] == "max_allocated")
    check("M3 boundary: 1,999,999,999 B is WITHIN", row["judged"] == "WITHIN", row)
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
    case("M10 a nonfinite output", mod("stock", lambda r: r.update(finite={"all": False, "nonfinite": ["graph_prefill_16384"]})))
    case("M11 a phase missing", mod("patched", lambda r: r["phases"].pop("P3")))
    case("M12 different devices", mod("stock", lambda r: r.update(device={"name": "NVIDIA H100"})))
    case("M13 50_memory/not_run", extra=lambda r: (r / "50_memory/not_run").write_text("x\n"))
    case("M14 the prefill sizes differ", mod("patched", lambda r: r.update(prefill_tokens=M.PREFILL[1:])))
    case("M15 a crash recorded", mod("patched", lambda r: r.update(error="RuntimeError: x")))
    case("M16 a measure is a bool, not an integer", mod("patched", lambda r: r["phases"]["P4"].update(nvml_max=True)))
    case("M17 a measure missing", mod("stock", lambda r: r["phases"]["P1"].pop("reserved")))
    case("M18 layers prepared out of order", mod("stock", lambda r: r["per_layer"].reverse()))
    case("M19 the record says the other arm", mod("stock", lambda r: r.update(arm="patched")))
    case("M20 rank 1, not the pre-registered rank 0", mod("patched", lambda r: r.update(rank=1)))
    case("M21 the stock arm skipped", extra=lambda r: (r / "50_memory/stock/skipped").write_text("x\n"))
    case("M22 an unreadable record", extra=lambda r: (r / "50_memory/stock/run/mem_stock.json").write_text("{not json"))
    for label, recs, extra in cases:
        rep = score(recs, extra)
        check(f"{label}: INCOMPLETE, exit 3", rep["status"] == "INCOMPLETE" and rep["exit"] == 3, rep["reasons"][:2])
    n = sum(RESULTS)
    print(f"EV1_MEM_SCORE_FIXTURES {n}/{len(RESULTS)} OK" + (f" failed={','.join(FAILED)}" if FAILED else ""))
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
