#!/usr/bin/env python3
"""Mutation test of box/ev1_mem_score.py (ev2, Sol's ev1 QA B1; stdlib only): dropping or contradicting any required record
must give INCOMPLETE, never COMPLETE, and never an exception. Every mutant is one change to the COMPLETE M1 fixture
(tests/fixtures_mem_score.py: the real dry-run records' field set, widened to the pre-registered shape), to one arm's
record or to the records on disk. NEUTRAL mutants (what differs between two good runs: times, the utc stamps, the
server and log records, a value moved inside its consistent range) must stay COMPLETE; a process-visibility gap
(nvml_procs_max 0 or the probe's -1 "unavailable") must stay COMPLETE AND raise its finding. Counted: mutants, INCOMPLETE ones,
COMPLETE outside the whitelist (must be 0), neutral broken (must be 0), crashes (must be 0).
  python3 -I -B serving/m0e_20261112_ev2/tests/mutation_mem_score.py
  python3 -I -B .../mutation_mem_score.py --ff-ev1 <ev1 packet dir>    fail-first: Sol's eight record cases (his
      review_probes.py) through ev1's own fixtures and scorer; exits 1 printing LEAK for every one ev1 reads COMPLETE"""
import argparse
import copy
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sol_cases():
    """Sol's review_probes.py record cases (REVIEW_ev1_sol.md B1 / B2), verbatim in effect."""
    def missing_nvml(r):
        for rec in r.values():
            rec["meter_source"] = "torch.cuda.mem_get_info (pynvml unavailable: ImportError)"
            for ph in rec["phases"].values():
                ph.update(nvml_samples=0, nvml_procs_max=-1)
    return [("empty capture inventories", lambda r: [v.update(captured=[]) for v in r.values()]),
            ("missing devices", lambda r: [v.pop("device", None) for v in r.values()]),
            ("missing persistent bytes", lambda r: r["patched"].pop("layers_bytes_after_P2")),
            ("NVML peak smaller than current", lambda r: r["patched"]["phases"]["P2"].update(nvml_max=0)),
            ("nonfinite list contradicts all=true", lambda r: r["patched"].update(finite={"all": True, "nonfinite": ["graph_prefill_16384"]})),
            ("P3 null instead of an object", lambda r: r["patched"]["phases"].update(P3=None)),
            ("fallback without NVML or any samples", missing_nvml)]


def ff_ev1(ev1: Path) -> int:
    F = load("ev1_fixtures_mem", ev1 / "tests/fixtures_mem_score.py")
    base = {a: F.record(a) for a in ("stock", "patched")}
    leaks = 0
    for name, f in sol_cases():
        r = copy.deepcopy(base)
        f(r)
        try:
            st = F.score(r)["status"]
        except Exception as exc:  # noqa: BLE001
            st = f"CRASH {type(exc).__name__}"
        if st != "INCOMPLETE":
            leaks += 1
            print(f"LEAK ev1 reads '{name}' as {st}")
        else:
            print(f"ok   ev1 reads '{name}' as INCOMPLETE")
    print(f"EV1_SCORER_LEAKS {leaks} of {len(sol_cases())}")
    return 1 if leaks else 0


def mutants(F, M):
    s0, p0 = F.record("stock"), F.record("patched")
    for arm in ("stock", "patched"):
        r0 = s0 if arm == "stock" else p0
        for k in sorted(r0):
            if k in ("server", "log", "env", "argv", "stage", "started_utc", "ended_utc", "seconds", "inputs", "ledger", "builds_loaded"):
                yield f"{arm}: drop {k} (an informational record)", True, arm, (lambda r, k=k: r.pop(k))
            elif k == "stopped":
                yield f"{arm}: stopped set", False, arm, (lambda r: r.update(stopped="P3: budget passed"))
            elif k != "error":
                yield f"{arm}: drop {k}", False, arm, (lambda r, k=k: r.pop(k))
        for ph in M.PHASES:
            yield f"{arm}: {ph} dropped", False, arm, (lambda r, ph=ph: r["phases"].pop(ph))
            yield f"{arm}: {ph} null", False, arm, (lambda r, ph=ph: r["phases"].update({ph: None}))
            yield f"{arm}: {ph} a list", False, arm, (lambda r, ph=ph: r["phases"].update({ph: [1]}))
            yield f"{arm}: {ph} mislabelled", False, arm, (lambda r, ph=ph: r["phases"][ph].update(phase="P9"))
            for key in sorted(M.PHASE_KEYS - {"phase", "utc"}):
                yield f"{arm}: {ph}.{key} dropped", False, arm, (lambda r, ph=ph, key=key: r["phases"][ph].pop(key))
                for bad in (-1, True, "1", 1.5, None):
                    # nvml_procs_max = -1 is the probe's own "process list unavailable": a disclosed finding, not a defect
                    neutral = "finding" if (key == "nvml_procs_max" and bad == -1) else False
                    yield f"{arm}: {ph}.{key} = {bad!r}", neutral, arm, (lambda r, ph=ph, key=key, bad=bad: r["phases"][ph].update({key: bad}))
            yield f"{arm}: {ph} +nvml_max (legacy)", False, arm, (lambda r, ph=ph: r["phases"][ph].update(nvml_max=1))
            for label, f in (
                    ("allocated > reserved", lambda v: v.update(allocated=v["reserved"] + 1, max_allocated=max(v["max_allocated"], v["reserved"] + 1))),
                    ("max_allocated < allocated", lambda v: v.update(max_allocated=v["allocated"] - 1)),
                    ("max_reserved < reserved", lambda v: v.update(max_reserved=v["reserved"] - 1)),
                    ("max_allocated > max_reserved", lambda v: v.update(max_allocated=v["max_reserved"] + 1)),
                    ("NVML now above its sampled max", lambda v: v.update(nvml_used_now=v["nvml_sampled_max"] + 1)),
                    ("NVML sampled min above now", lambda v: v.update(nvml_sampled_min=v["nvml_used_now"] + 1)),
                    ("a failed sample", lambda v: v.update(nvml_sample_errors=1)),
                    ("CUDA free above total", lambda v: v.update(mem_get_info_free=v["mem_get_info_total"] + 1)),
                    ("CUDA total above NVML's", lambda v: v.update(mem_get_info_total=F.DEVICE["total"] + 1, mem_get_info_free=0)),
                    ("CUDA total differs from the other phases", lambda v: v.update(mem_get_info_total=v["mem_get_info_total"] - 1))):
                yield f"{arm}: {ph} {label}", False, arm, (lambda r, ph=ph, f=f: f(r["phases"][ph]))
            if ph in M.LASTING:
                yield f"{arm}: {ph} no sample", False, arm, (lambda r, ph=ph: r["phases"][ph].update(nvml_samples=0))
            yield f"{arm}: {ph} NVML now moved inside its range", True, arm, (lambda r, ph=ph: r["phases"][ph].update(
                nvml_used_now=r["phases"][ph]["nvml_used_now"] + 1))
            yield f"{arm}: {ph} utc changed", True, arm, (lambda r, ph=ph: r["phases"][ph].update(utc="2026-11-13T00:00:00Z"))
        for label, f in (
                ("per_layer one dropped", lambda r: r["per_layer"].pop(30)),
                ("per_layer two swapped", lambda r: r["per_layer"].__setitem__(slice(3, 5), r["per_layer"][4:2:-1])),
                ("per_layer one duplicated", lambda r: r["per_layer"].insert(7, dict(r["per_layer"][7]))),
                ("per_layer held 0", lambda r: r["per_layer"][9].update(held_bytes=0)),
                ("per_layer peak below allocated", lambda r: r["per_layer"][9].update(allocated_after=5, peak_allocated=4, peak_reserved=4)),
                ("per_layer reserved peak below allocated peak", lambda r: r["per_layer"][9].update(peak_allocated=5, peak_reserved=4)),
                ("per_layer fast not a bool", lambda r: r["per_layer"][9].update(fast=1)),
                ("per_layer seconds negative", lambda r: r["per_layer"][9].update(seconds=-1)),
                ("per_layer an entry null", lambda r: r["per_layer"].__setitem__(9, None)),
                ("per_layer not a list", lambda r: r.update(per_layer={"1": 1})),
                ("fast_layers off by one", lambda r: r.update(fast_layers=r["fast_layers"] + 1)),
                ("natives one entry dropped", lambda r: r.update(natives_per_layer=r["natives_per_layer"][1:], natives_bytes=sum(r["natives_per_layer"][1:]))),
                ("natives one below codes + scales", lambda r: r.update(natives_per_layer=[905_969_663] + r["natives_per_layer"][1:],
                                                                       natives_bytes=905_969_663 + sum(r["natives_per_layer"][1:]))),
                ("natives total not the sum", lambda r: r.update(natives_bytes=r["natives_bytes"] + 1)),
                ("layers_bytes_after_P2 + 1", lambda r: r.update(layers_bytes_after_P2=r["layers_bytes_after_P2"] + 1)),
                ("shared scratch negative", lambda r: r.update(shared_scratch_bytes=-1)),
                ("captures empty", lambda r: r.update(captured=[])),
                ("captures one dropped", lambda r: r["captured"].pop(40)),
                ("captures two swapped", lambda r: r["captured"].__setitem__(slice(0, 2), r["captured"][1::-1])),
                ("captures one duplicated", lambda r: r["captured"].insert(3, dict(r["captured"][3]))),
                ("captures a phase relabelled", lambda r: r["captured"][80].update(phase="prefill")),
                ("captures allocated > reserved", lambda r: r["captured"][5].update(allocated=r["captured"][5]["reserved"] + 1)),
                ("captures bytes missing", lambda r: r["captured"][5].pop("reserved")),
                ("finite all false", lambda r: r["finite"].update(all=False)),
                ("finite a nonfinite entry", lambda r: r["finite"].update(nonfinite=["eager_prefill_16384"])),
                ("finite checked 188", lambda r: r["finite"].update(checked=188)),
                ("finite not an object", lambda r: r.update(finite=True)),
                ("device name not H200", lambda r: r["device"].update(name="NVIDIA H100 80GB HBM3")),
                ("device capability 12.0", lambda r: r["device"].update(capability=[12, 0])),
                ("device total 0", lambda r: r["device"].update(total=0)),
                ("tree file one md5 changed", lambda r: r["tree_files"].update({"python/sglang/srt/environ.py": "0" * 32})),
                ("tree file one absent", lambda r: r["tree_files"].update({"python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py": None})),
                ("tree files the other arm's", lambda r: r.update(tree_files=__import__("ev1_mem_score_m").expected_tree(
                    "stock" if r["arm"] == "patched" else "patched"))),
                ("sglang from the image", lambda r: r.update(sglang_file="/sgl-workspace/sglang/python/sglang/__init__.py")),
                ("rank 1", lambda r: r.update(rank=1)),
                ("arm mislabelled", lambda r: r.update(arm="x")),
                ("complete false", lambda r: r.update(complete=False)),
                ("an error recorded", lambda r: r.update(error="RuntimeError")),
                ("sampler source fallback", lambda r: r.update(meter_source="torch.cuda.mem_get_info (pynvml unavailable: ImportError)")),
                ("sampler interval shortened to 10 ms", lambda r: r.update(sampler_interval_s=0.01)),
                ("layers planned 0..59", lambda r: r.update(layers_planned=list(range(60)))),
                ("decode sizes ascending", lambda r: r.update(decode_tokens=sorted(r["decode_tokens"])))):
            yield f"{arm}: {label}", False, arm, f
        yield f"{arm}: per_layer seconds changed", True, arm, (lambda r: r["per_layer"][3].update(seconds=9.9))
        yield f"{arm}: server record changed", True, arm, (lambda r: r.update(server={"published": "other"}))
    yield "stock: a fast layer", False, "stock", (lambda r: [r["per_layer"][0].update(fast=True), r.update(fast_layers=1)])
    yield "stock: a shared scratch", False, "stock", (lambda r: r.update(shared_scratch_bytes=1))
    yield "patched: no scratch with fast layers", False, "patched", (lambda r: r.update(shared_scratch_bytes=0))
    yield "patched: switch off", False, "patched", (lambda r: r.update(switch_on=False))
    yield "patched: native bytes differ from stock's", False, "patched", (lambda r: r.update(
        natives_per_layer=[r["natives_per_layer"][0] + 1] + r["natives_per_layer"][1:], natives_bytes=r["natives_bytes"] + 1))
    yield "patched: device differs from stock's", False, "patched", (lambda r: r["device"].update(total=r["device"]["total"] - 1))
    yield "patched: a process-visibility gap (a finding only)", "finding", "patched", (lambda r: r["phases"]["P4"].update(nvml_procs_max=0))
    for name, f in sol_cases():
        yield f"Sol: {name}", False, "both", f


def disk_mutants():
    yield "disk: stock exitcode 4", (lambda d: (d / "50_memory/stock/exitcode").write_text("4\n"))
    yield "disk: patched exitcode missing", (lambda d: (d / "50_memory/patched/exitcode").unlink())
    yield "disk: stock record not JSON", (lambda d: (d / "50_memory/stock/run/mem_stock.json").write_text("{"))
    yield "disk: stock record a list", (lambda d: (d / "50_memory/stock/run/mem_stock.json").write_text("[]"))
    yield "disk: patched record missing", (lambda d: (d / "50_memory/patched/run/mem_patched.json").unlink())
    yield "disk: skipped marker", (lambda d: (d / "50_memory/patched/skipped").write_text("x\n"))
    yield "disk: not_run marker", (lambda d: (d / "50_memory/not_run").write_text("x\n"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ff-ev1", type=Path)
    a = ap.parse_args()
    if a.ff_ev1:
        return ff_ev1(a.ff_ev1.resolve())
    F = load("fixtures_mem_score", HERE / "fixtures_mem_score.py")
    M = F.M
    sys.modules["ev1_mem_score_m"] = M
    base = {x: F.record(x) for x in ("stock", "patched")}
    assert F.score(base)["status"] == "COMPLETE"
    n = inc = leaks = broken = crashes = 0
    out = []
    for label, neutral, arm, f in mutants(F, M):
        r = copy.deepcopy(base)
        n += 1
        try:
            if arm == "both":
                f(r)
            else:
                f(r[arm])
            rep = F.score(r)
        except Exception as exc:  # noqa: BLE001
            crashes += 1
            out.append(f"CRASH {label}: {type(exc).__name__}: {exc}"[:200])
            continue
        st = rep["status"]
        inc += st == "INCOMPLETE"
        if neutral and (st != "COMPLETE" or (neutral == "finding" and not any("NVML listed no process" in x for x in rep["findings"]))):
            broken += 1
            out.append(f"NEUTRAL BROKEN {label}: {rep['reasons'][:2]} findings {rep['findings'][:1]}")
        if not neutral and st != "INCOMPLETE":
            leaks += 1
            out.append(f"LEAK {label}: COMPLETE")
    for label, f in disk_mutants():
        n += 1
        try:
            rep = F.score(copy.deepcopy(base), f)
        except Exception as exc:  # noqa: BLE001
            crashes += 1
            out.append(f"CRASH {label}: {type(exc).__name__}")
            continue
        inc += rep["status"] == "INCOMPLETE"
        if rep["status"] != "INCOMPLETE":
            leaks += 1
            out.append(f"LEAK {label}: COMPLETE")
    for x in out[:30]:
        print("  " + x)
    ok = leaks == 0 and broken == 0 and crashes == 0 and n > 400
    print(f"EV2_MEM_SCORE_MUTATION {'OK' if ok else 'FAIL'}: {n} mutants, {inc} INCOMPLETE, {leaks} COMPLETE outside the whitelist, "
          f"{broken} neutral broken, {crashes} crashes")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
