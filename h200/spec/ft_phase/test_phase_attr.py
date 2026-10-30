#!/usr/bin/env python3
"""CPU tests of phase_attr / phase_report on synthetic SASS plus the real sk2 export in the repo (if present)."""
import csv
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import phase_attr as pa  # noqa: E402
import phase_report  # noqa: E402

HDR = ["Address", "Source", "Warp Stall Sampling (All Samples)", "Warp Stall Sampling (Not-issued Samples)", "Instructions Executed",
       "stall_barrier", "stall_long_sb", "stall_wait", "stall_selected"]
BASE = 0x7000


def sass(lines):
    """lines: [(text, samples, executed, {stall: n})] -> block rows (16 B per instruction)."""
    rows = []
    for i, (txt, sm, ex, st) in enumerate(lines):
        rows.append(f"{BASE + 16 * i:#x}|{txt}|{sm}|0|{ex}|{st.get('barrier', 0)}|{st.get('long_sb', 0)}|{st.get('wait', 0)}|{st.get('selected', 0)}")
    return rows


def write_csv(path, kernels):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        for name, rows in kernels:
            w.writerow(["Kernel Name", name])
            w.writerow(HDR)
            for r in rows:
                w.writerow(r.split("|"))


def a(i):
    return f"{BASE + 16 * i:#x}"


def mma_kernel():
    # 5..10 = one MMA loop: SYNCS.PHASECHK, LOP3, PRMT, IMAD, HGMMA, @!P0 BRA back to the PHASECHK
    return sass([
        ("LDC R1, c[0x0][0x28]", 5, 10, {}),                                            # 0 other
        ("LDG.E.128 R4, [R2]", 20, 30, {"long_sb": 20}),                                  # 1 load
        ("LDGSTS.E.BYPASS.128 [R8], [R6]", 10, 10, {}),                                    # 2 load
        ("UTMALDG.2D [UR4], [UR6]", 4, 4, {}),                                             # 3 load
        ("DEPBAR.LE SB0, 0x0", 6, 6, {"wait": 6}),                                         # 4 load (cp.async wait)
        ("SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [R52+0x100], R9", 3, 90, {}),                 # 5 barrier_wait   (loop start)
        ("LOP3.LUT R7, R7, 0xf8, RZ, 0xc0, !PT", 30, 100, {"selected": 30}),               # 6 dequant
        ("PRMT R9, R7, 0x5410, R8", 25, 100, {}),                                          # 7 dequant
        ("IMAD R6, R57, 0x1200, R6", 15, 100, {}),                                         # 8 dequant
        ("HGMMA.64x128x16.F32.BF16 R24, gdesc[UR4], R24, !UPT", 50, 90, {"wait": 20}),      # 9 mma (inside the loop)
        ("@!P0 BRA " + a(5), 40, 100, {"long_sb": 40}),                                    # 10: backward BRA consuming the PHASECHK predicate -> barrier_wait
        ("LDS.64 R10, [R67]", 12, 90, {}),                                                 # 11 smem_load
        ("WARPGROUP.DEPBAR.LE gsb0, 0x0", 8, 8, {}),                                       # 12 mma
        ("FADD R30, R30, R50", 7, 8, {}),                                                  # 13 epilogue (after the last MMA)
        ("SHFL.BFLY PT, R3, R3, 0x10, 0x1f", 5, 8, {}),                                    # 14 epilogue
        ("STG.E.128 [R2], R4", 9, 8, {}),                                                  # 15 epilogue_store
        ("RED.E.ADD.F32.FTZ.RN.STRONG.GPU [R2], R5", 11, 8, {}),                            # 16 atomics_merge
        ("ACQBULK", 13, 8, {"wait": 13}),                                                  # 17 pdl_wait
        ("EXIT", 0, 8, {}),                                                                # 18 other
    ])


def spin_kernel():
    # NANOSLEEP + strong poll loop only: every instruction is barrier_wait
    return sass([
        ("MOV R1, 0x1", 1, 1, {}),                                                         # 0 other
        ("LDG.E.STRONG.GPU R2, [R4]", 20, 50, {}),                                         # 1 loop start: strong load
        ("ISETP.NE.AND P0, PT, R2, RZ, PT", 10, 50, {}),                                   # 2
        ("@!P0 NANOSLEEP 0x20", 30, 50, {}),                                               # 3
        ("@!P0 BRA " + a(1), 15, 50, {}),                                                  # 4 backward
        ("STG.E [R6], R2", 2, 1, {}),                                                      # 5 epilogue? no MMA -> store
        ("EXIT", 0, 1, {}),
    ])


def gemv_kernel():
    return sass([("LDG.E.128 R4, [R2]", 40, 100, {}), ("FFMA R5, R4, R6, R5", 30, 100, {}), ("IADD3 R2, R2, 0x10, RZ", 10, 100, {}),
                 ("STG.E [R8], R5", 20, 10, {}), ("EXIT", 0, 10, {})])


def run():
    fails = []

    def check(c, m):
        if not c:
            fails.append(m)
            print("FAIL", m)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        write_csv(d / "x.csv", [("void mma_k<1>(int)", mma_kernel()), ("void spin_k<1>(int)", spin_kernel()), ("void gemv_k(int)", gemv_kernel())])
        bl = pa.read_blocks(d / "x.csv")
        check(len(bl) == 3 and len(bl[0]["rows"]) == 19, "reader")
        ph, info = pa.classify_block(bl[0]["rows"])
        want = ["other", "load", "load", "load", "load", "barrier_wait", "dequant", "dequant", "dequant", "mma", "barrier_wait", "smem_load",
                "mma", "epilogue_store", "epilogue_store", "epilogue_store", "atomics_merge", "pdl_wait", "other"]
        for i, (g, w) in enumerate(zip(ph, want)):
            check(g == w, f"mma_kernel insn {i}: {g} != {w}")
        check(info["has_mma"] and info["n_loops"] == 1, f"info {info}")
        ph2, info2 = pa.classify_block(bl[1]["rows"])
        check(ph2[1:5] == ["barrier_wait"] * 4 and ph2[5] == "epilogue_store" and info2["n_wait_loops"] == 1, f"wait loop {ph2}")
        ph3, _ = pa.classify_block(bl[2]["rows"])
        check(ph3 == ["load", "compute_alu", "other", "epilogue_store", "other"], f"gemv {ph3}")
        t = pa.block_table(bl[0])
        tot = sum(v["samples"] for v in t["phases"].values())
        check(abs(tot - t["samples"]) < 1e-9 and t["samples"] == sum(int(r.split("|")[2]) for r in mma_kernel()), "phases partition the samples")
        rows = pa.rows_for_block(t, 10.0, {})
        check(abs(sum(r["sample_share"] for r in rows) - 1.0) < 1e-3, "shares sum to 1")
        check(abs(sum(r["phase_us"] for r in rows) - 10.0) < 0.02, "phase us sum to the clean kernel time")
        # e2e phase_report: spin marker, two kernels, a second shape
        write_csv(d / "ncu_t.sass.csv", [("void at::native::spin_kernel(long)", gemv_kernel()), ("void mma_k<1>(int)", mma_kernel()),
                                         ("void gemv_k(int)", gemv_kernel()), ("void at::native::spin_kernel(long)", gemv_kernel()),
                                         ("void gemv_k(int)", gemv_kernel())])
        (d / "ncu_t.schedule.json").write_text(json.dumps({"shapes": [
            {"index": 0, "label": "s0", "weight": 3, "task_floor_us": 5.0}, {"index": 1, "label": "s1", "weight": 1, "task_floor_us": 6.0}]}))
        with open(d / "kernels_n.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["shape_idx", "shape", "weight", "ordinal", "kernel", "dur_us", "dur_p10", "dur_p90", "excl_us", "overlap_us", "start_us"])
            w.writerow([0, "s0", 3, 0, "[CUDA memset]", 0.3, 0, 0, 0.3, 0, 0])
            w.writerow([0, "s0", 3, 1, "void mma_k<1>(int)", 10.0, 0, 0, 10.0, 0, 1])
            w.writerow([0, "s0", 3, 2, "void gemv_k(int)", 4.0, 0, 0, 4.0, 0, 12])
            w.writerow([1, "s1", 1, 0, "void gemv_k(int)", 3.0, 0, 0, 3.0, 0, 0])
        with open(d / "gaps_n.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["shape_idx", "shape", "before_ordinal", "after_ordinal", "before", "after", "gap_us", "n_present"])
            w.writerow([0, "s0", 1, 2, "m", "g", 0.7, 20])
        rc = phase_report.main(["--dir", str(d), "--tag", "t", "--problem", "synthetic", "--times", str(d / "kernels_n.csv"), "--gaps", str(d / "gaps_n.csv")])
        check(rc == 0, "phase_report rc")
        lines = (d / "phase_synthetic_t.csv").read_text().splitlines()
        check(len(lines) > 20, "phase csv rows")
        md = (d / "phase_synthetic_t.md").read_text()
        check("gap" in md and "10.00" in md, "md has the gap row and the clean time")
        agg = list(csv.DictReader(open(d / "phase_agg_synthetic_t.csv")))
        check(len(agg) == 2 and abs(float(agg[0]["sum_us"]) - 14.0) < 0.05, f"shape 0 sums to 10 + 4 us: {agg[0] if agg else None}")
    # the real decode sk2 export: partition property + wait loops found
    real = REPO / "h200/results/s8d_ncu/sec.sass.csv"
    if real.exists():
        bl = pa.read_blocks(real)[:3]
        for b in bl:
            t = pa.block_table(b)
            check(t and abs(sum(v["samples"] for v in t["phases"].values()) - t["samples"]) < 1e-6, "real: partition")
            check(t["phases"]["mma"]["n_static"] > 0 and t["phases"]["barrier_wait"]["samples"] > 0, "real: mma + barrier phases populated")
    else:
        print("SKIP real sk2 export (not present)")
    return fails


if __name__ == "__main__":
    f = run()
    print("TEST_PHASE_ATTR", "FAIL %d" % len(f) if f else "OK")
    sys.exit(1 if f else 0)
