#!/usr/bin/env python3
"""CPU unit tests of ftlib / nsys_report / ft2_report / phase_attr / phase_report.   python3 test_ftlib.py   (GPU-free)

The prefill floor test imports problems/prefill_layer/reference.py (needs torch: run with .venv-judge/bin/python); it is
skipped with a notice where torch is missing.
"""
import csv
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "h200"))
sys.path.insert(0, str(REPO / "h200/spec/ft2"))
import ftlib  # noqa: E402
import nsys_report  # noqa: E402
import phase_attr as pa  # noqa: E402
import phase_report  # noqa: E402

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("FAIL", msg)


def ev(start, dur, name):
    return {"start": float(start), "dur": float(dur), "end": float(start + dur), "name": name, "stream": "7", "device": "0",
            "grid": "", "block": "", "node": ""}


def test_exclusive_and_gaps():
    # A [0,10], B starts at 8 (PDL overlap) ends 20, gap 20..25, C [25,30]
    an = ftlib.analyse_replay([ev(0, 10, "A"), ev(8, 12, "B"), ev(25, 5, "C")])
    check(an["span_ns"] == 30, "span 30")
    check(an["excl_ns"] == [10, 10, 5], f"excl {an['excl_ns']}")
    check(an["overlap_ns"] == [0, 2, 0], f"overlap {an['overlap_ns']}")
    check(an["gaps"] == [(1, 2, 5)], f"gaps {an['gaps']}")
    check(sum(an["excl_ns"]) + sum(g[2] for g in an["gaps"]) == an["span_ns"], "excl + gaps = span")
    # a kernel fully inside another one owns nothing
    an = ftlib.analyse_replay([ev(0, 20, "A"), ev(5, 5, "B")])
    check(an["excl_ns"] == [20, 0], f"nested {an['excl_ns']}")


def mk_trace(n_shapes_iters):
    """spin(gate) flush spin(start) kernels spin(end) per iteration; two shapes."""
    t, evs = 0, []
    for si, (iters, kn) in enumerate(n_shapes_iters):
        for _ in range(iters):
            evs.append(ev(t, 300000, "void at::native::spin_kernel(long)")); t += 300000
            evs.append(ev(t, 100000, "void at::native::reduce_kernel<...>")); t += 100000
            evs.append(ev(t, 1000, "void at::native::spin_kernel(long)")); t += 2000
            for j in range(kn):
                evs.append(ev(t, 5000 + 1000 * j, f"k{si}_{j}")); t += 5000 + 1000 * j + 500   # 0.5 us gap
            evs.append(ev(t, 1000, "void at::native::spin_kernel(long)")); t += 2000
        for _ in range(6):
            evs.append(ev(t, 1000, "void at::native::spin_kernel(long)")); t += 1100       # shape separator (right behind the last end marker)
        evs.append(ev(t, 50, "capture_warm_kernel")); t += 1000      # stray kernel between shapes: must be ignored
    return evs


def test_cut_and_report():
    evs = mk_trace([(5, 2), (5, 3)])
    segs = ftlib.split_segments(evs)
    check(len(segs) == 2 and len(ftlib.cut_replays(segs[0])) == 5 and len(ftlib.cut_replays(segs[1])) == 5, "2 segments, 5 replays each")
    sched = {"overhead": {"overhead_ns": 4000}, "shapes": [
        {"index": 0, "label": "s0", "weight": 1, "warm": 1, "reps": 4}, {"index": 3, "label": "s3", "weight": 2, "warm": 1, "reps": 4}]}
    res = nsys_report.build(evs, sched)
    check(not res["warnings"], f"warnings {res['warnings']}")
    s0 = res["shapes"][0]["summary"]
    s3 = res["shapes"][3]["summary"]
    check(len(s0["kernels"]) == 2 and len(s3["kernels"]) == 3, "kernel counts")
    check(abs(s0["span_us"] - (5.0 + 6.0 + 0.5)) < 1e-6, f"span {s0['span_us']}")
    check(abs(s0["gaps"][0]["us"] - 0.5) < 1e-6, "gap 0.5 us")
    with tempfile.TemporaryDirectory() as td:
        nsys_report.write_tables(res, Path(td), "n")
        check((Path(td) / "kernels_n.csv").exists(), "kernels csv")
        # ft2 table on top of it
        d = Path(td)
        for tag, off in (("A", 0.0), ("B", 0.05)):
            with open(d / f"time_{tag}.jsonl", "w") as fh:
                for idx, lab, base in ((0, "s0", 12.0), (3, "s3", 20.0)):
                    fh.write(json.dumps({"index": idx, "label": lab, "weight": 1, "n": 5, "p10_us": base, "p50_us": base + 4.0 + off, "load": "L",
                                         "p90_us": base + 5, "task_floor_us": 8.0, "ref_floor_us": 8.0}) + "\n")
        (d / "nsys_n.schedule.json").write_text(json.dumps(sched))
        import ft2_report
        rows, checks, aa = ft2_report.build(d, "bf16")
        kinds = {r["kind"] for r in rows}
        check({"total", "busy", "gap"} <= kinds, f"kinds {kinds}")
        tot = [r for r in rows if r["kind"] == "total" and r["shape"] == "s0"][0]
        # fixture: p50 16.0 (A), overhead default 4.06 us -> clean 11.94, floor 8.0
        check(abs(float(tot["excess_us"]) - (16.0 - 4.06 - 8.0)) < 2e-3, f"excess {tot['excess_us']}")
        check(float(tot["score_pct_per_us"]) > 0, "score weight per us")
        main_rows = [r for r in rows if r["kind"] == "busy" and r["floor_sol_us"] != ""]
        check(len(main_rows) == 2, "one floor-bearing main kernel per bf16 shape")
        check(any("G3" in c for c in checks), "A/A line present")
        ftlib.write_rows(d / "t.csv", rows)
        back = ftlib.read_rows(d / "t.csv")
        check(list(back[0].keys())[:8] == ["problem", "file", "shape", "idx", "item", "role", "kind", "clean_us"], "FT-1 column order")


def test_smi():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "smi.csv"
        lines = []
        for i in range(10):
            lines.append(f"2026/10/31 10:00:0{i}.100, 1830 MHz, 3201 MHz, 0x0000000000000000, 95 %, 450.0 W")
        for i in range(5):
            lines.append(f"2026/10/31 10:00:1{i}.100, 1500 MHz, 3201 MHz, 0x0000000000000004, 90 %, 700.0 W")
        for i in range(5):
            lines.append(f"2026/10/31 10:00:2{i}.100, 345 MHz, 3201 MHz, 0x0000000000000001, 0 %, 90.0 W")   # idle: dropped
        p.write_text("\n".join(lines) + "\n")
        s = ftlib.smi_summary(p)
        check(s["n_busy"] == 15 and s["n_all"] == 20, f"counts {s}")
        check(abs(s["sw_power_cap_frac"] - 5 / 15) < 1e-9, "cap fraction busy-only")
        check(s["sm_mhz_min"] == 1500, "idle samples excluded from the clock stats")


def test_prefill_components():
    try:
        import replica_core as rc
        prob = rc.Problem("prefill")
    except Exception as e:  # noqa: BLE001
        print("SKIP prefill component test:", type(e).__name__, str(e)[:80])
        return
    ref = prob.ref
    for kw in (dict(batch=1, ctx=80000, layer="sliding", q_len=753), dict(batch=4, ctx=80000, layer="full", q_len=753),
               dict(batch=1, ctx=32768, layer="full", q_len=16384, router_load=9000.0, router_distinct=20.0),
               dict(batch=1, ctx=100, layer="sliding", q_len=4)):
        comp = ftlib.prefill_components(ref, **kw)
        b = sum(x for x, _ in comp.values())
        f = sum(x for _, x in comp.values())
        want = ref.speed_of_light_ns(**kw, hw=rc.JUDGE_HW) / 1e3
        got = ftlib.sol_us(b, f)
        check(abs(got - want) / want < 1e-9, f"component totals reproduce the reference SOL {kw}: {got} vs {want}")
        fl = ftlib.component_floors_us(comp)
        check(sum(fl.values()) >= want * (1 - 1e-9), "component floors add up to >= the judge floor")
    # the TASK floor column == the formula (the G1 gate) for bf16 and prefill without hidden fields
    for name in ("bf16",):
        p2 = rc.Problem(name)
        for c in p2.scored():
            ref_us = p2.ref.speed_of_light_ns(**p2.kwargs(c), hw=rc.JUDGE_HW) / 1e3
            check(abs(ref_us - c["_floor_us"]) / c["_floor_us"] < 0.01 + 0.06 / c["_floor_us"],
                  f"bf16 TASK floor {c['_floor_us']} vs formula {ref_us:.2f} {rc.case_label(c)}")
    check(ftlib.prefill_group("nvjet_sm90_tst_128x192") == "dense_gemm" and ftlib.prefill_group("void okc_moe::moe_fused_persistent<1>") == "experts"
          and ftlib.prefill_group("void okc_attn::attn_fwd_kernel<3>") == "attention" and ftlib.prefill_group("_combine_kernel") == "glue",
          "prefill_group")


if __name__ == "__main__":
    test_exclusive_and_gaps()
    test_cut_and_report()
    test_smi()
    test_prefill_components()
    import test_phase_attr
    FAILS.extend(test_phase_attr.run())
    import test_phase_shapes
    FAILS.extend(test_phase_shapes.run())
    print("TEST_FTLIB", "FAIL %d" % len(FAILS) if FAILS else "OK")
    sys.exit(1 if FAILS else 0)
