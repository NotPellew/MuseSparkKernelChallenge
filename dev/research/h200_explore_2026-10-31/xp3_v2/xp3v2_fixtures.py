"""CPU-only FABRICATED data for the XP3 v2 tests (never used by the job). Everything here is made up to exercise rules; no number is a
measurement. Builds complete receipts, smi logs, window markers, nsys traces and a whole results directory."""
from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import xp3v2_analyze as an
import xp3v2_spec as S

ARM_GRID = 264


def fab_receipt(mode="measure", block=1, reps=S.REPS, *, zeros=0.2, rnd=1.0, judge=1.0, aa=1.0, o1_scale=1.0, noise=0.004, seed=3,
                t0=1_000_000.0, dur=4.0):
    r = random.Random(seed + block)
    kinds = S.KINDS if mode != "nsys" else S.NSYS_KINDS
    fac = {"zeros": zeros, "random": rnd, "judge_bf16": judge}
    ident = {"md5_ok": True, "mapped_in_process": True}
    so = {"so1": {"md5": "a" * 32, **ident}, "so3": {"md5": "b" * 32, **ident}}
    rec = {"schema": S.SCHEMA, "mode": mode, "block": block, "reps": reps, "warm_rounds": 3, "status": "COMPLETE", "why": "", "tag": mode,
           "capability": {"call_rc": 0, "vmm_rc": 0, "vmm_value": 1, "comp_rc": 0, "comp_value": 1, "gran_min_ord_rc": 0, "gran_min_ord": 2097152,
                          "gran_rec_ord_rc": 0, "gran_rec_ord": 2097152, "gran_min_comp_rc": 0, "gran_min_comp": 2097152,
                          "gran_rec_comp_rc": 0, "gran_rec_comp": 2097152},
           "device": {"name": "NVIDIA H200", "uuid": "GPU-417689ee", "cc": [9, 0], "sms": 132},
           "binaries": {"before": so, "loaded": so, "after": so}, "layout": {"sizeof_prop": 32, "alloc_flags_offset": 24, "comp_generic": 1,
                                                                            "cuda_error_not_supported": 801, "cuda_version_header": 13000},
           "reader_arms": {str(u): {"U": u, "grid": ARM_GRID} for u in S.READERS},
           "data": {"zeros": {"md5": an.ZEROS_MD5, "bytes": S.NMAX}, "random": {"md5": "c" * 32, "bytes": S.NMAX},
                    "judge_bf16": {"md5": "d" * 32, "bytes": S.NMAX, "entropy_bits_even_bytes": 7.99, "entropy_bits_odd_bytes": 5.1}},
           "runner_md5": "e" * 32, "spec_md5": "f" * 32, "reference_py_md5": "1" * 32, "checks_py_md5": "2" * 32,
           "window": {"start_epoch": t0, "end_epoch": t0 + dur}}
    rec["alloc"] = [{"dataset": ds, "kind": k, "rc": 0, "stage": 0, "granted": 1 if k == "C" else 0, "rounded": S.NMAX, "gran": 2097152,
                     "requested": 1 if k == "C" else 0, "rollback_failures": 0, "err": "OK"} for ds in S.DATASETS for k in kinds]
    for ph in ("pre", "post"):
        rec[f"byte_checks_{ph}"] = [{"phase": ph, "dataset": ds, "kind": k, "bytes_identical": True, "granted": 1 if k == "C" else 0,
                                     "rounded": S.NMAX} for ds in S.DATASETS for k in kinds]
        rec[f"numerics_{ph}"] = [{"phase": ph, "dataset": ds, "size": sz, "U": u, "kind": k, "ok": True, "got": 7, "want": 7,
                                  "tail_untouched": True, "zero_partials_ok": True if ds == "zeros" else None, "grid": ARM_GRID}
                                 for ds in S.DATASETS for sz in S.SIZE_NAMES for u in S.READERS for k in kinds]
    n_buf = len(S.DATASETS) * len(kinds)
    rec["cleanup"] = {"graphs_reset": len(S.DATASETS) * len(S.SIZES) * len(S.READERS) * len(kinds), "errors": [], "all_ok": True,
                      "vmm": {"all_ok": True, "buffers": [{"dataset": "x", "kind": "y", "unmap": 0, "addrfree": 0, "release": 0, "ok": True}] * n_buf}}
    if mode != "nsys":
        cells = {}
        for ds in S.DATASETS:
            for sname, nb in S.SIZES:
                base = (nb / 4.0e12 * 1e6 + 3.0) * o1_scale
                ser = {}
                for u in S.READERS:
                    for k, f in (("O1", 1.0), ("O2", aa), ("C", fac[ds])):
                        ser[f"U{u}_{k}"] = [base * f * (1 + r.gauss(0, noise)) for _ in range(reps)]
                cells[f"{ds}/{sname}"] = {"bytes": nb, "cold_gross_us": ser}
        rec["cells"] = cells
    return rec


def fab_smi(path: Path, t0, t1, *, sm=1830, mem=3201, bits=0x0, util=60, period=0.1, pre=1.0, post=1.0, drop_between=None, start_late=0.0):
    lines = []
    t = t0 - pre + start_late
    while t <= t1 + post:
        if not (drop_between and drop_between[0] <= t <= drop_between[1]):
            lt = time.localtime(t)
            frac = f"{int((t % 1) * 1000):03d}"
            lines.append(f"{time.strftime('%Y/%m/%d %H:%M:%S', lt)}.{frac}, {sm} MHz, {mem} MHz, 0x{bits:016X}, 250.00 W, {util} %")
        t += period
    Path(path).write_text("\n".join(lines) + "\n")


def fab_trace(res: Path, *, flush_sig=("memset", "reduce"), flush_us=120.0, streams=1, drop_flush=False, extra_op=None, drop_units=0,
              c_factor=1.0, reader_name="void xp1::alu_stream<(int){u}, (int)0, (int)0, (int)0>(const int4 *, long long, unsigned int *)",
              grid=ARM_GRID, overlap=False):
    sched = S.expected_schedule(S.NSYS_REPS)
    doc = {"events": [{**e, "grid": grid if grid else ARM_GRID, "profiled_gross_us": 20.0} for e in sched], "reader_block": S.READER_BLOCK,
           "reader_arms": {str(u): {"grid": ARM_GRID} for u in S.READERS}, "reps": S.NSYS_REPS, "kinds": S.NSYS_KINDS}
    (res / "nsys_schedule.json").write_text(json.dumps(doc))
    cols = ["Start (ns)", "Duration (ns)", "CorrId", "GrdX", "GrdY", "GrdZ", "BlkX", "BlkY", "BlkZ", "Reg/Trd", "StcSMem (MB)", "DymSMem (MB)",
            "Bytes (MB)", "Throughput (MB/s)", "SrcMemKd", "DstMemKd", "Device", "Ctx", "GreenCtx", "Strm", "Name"]
    rows, t = [], 1_000_000.0
    corr = 1

    def row(name, dur_ns, grid_x="", blk_x="", strm=7):
        nonlocal t, corr
        mb = "0.000" if name == "[CUDA memset]" else ("0.005" if "memcpy" in name else "")
        gx = "" if grid_x == "" else grid_x
        rows.append([f"{t:.0f}", f"{dur_ns:.0f}", corr, gx, "" if gx == "" else 1, "" if gx == "" else 1, blk_x, "" if gx == "" else 1,
                     "" if gx == "" else 1, 32, 0, 0, mb, "", "", "", "NVIDIA H200 (0)", 1, "", strm, name])
        t += dur_ns + (0 if overlap and False else 800)
        corr += 1

    for i, e in enumerate(sched):
        if i < drop_units:
            continue
        if not drop_flush:
            if "memset" in flush_sig:
                row("[CUDA memset]", 1000)
            if "reduce" in flush_sig:
                row("void at::native::reduce_kernel<(int)128, (int)4, at::native::ReduceOp<float>>(T3)", flush_us * 1e3, 8, 128)
            if "dtod" in flush_sig:
                row("[CUDA memcpy Device-to-Device]", 5000)
        base = e["bytes"] / 4.0e12 * 1e9 + 3000
        dur = base * (c_factor if e["kind"] == "C" else 1.0)
        row(reader_name.format(u=e["U"]), dur, grid, S.READER_BLOCK, strm=7 if streams == 1 or i % 2 == 0 else 8)
        t += 5000
    if extra_op:
        row(extra_op, 2000)
    with open(res / "nsys_cuda_gpu_trace.csv", "w", newline="") as f:
        f.write("Generating CSV data...\n")
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


def fab_result(res: Path, *, p4_ok=True, with_profile=True, seed=3, **kw):
    """a complete, valid fabricated results directory; keyword args go to fab_receipt for the clean blocks"""
    res = Path(res)
    res.mkdir(parents=True, exist_ok=True)
    (res / "hw_receipt.csv").write_text("name, uuid, driver_version\nNVIDIA H200, GPU-417689ee-46b6, 580.173.02\n")
    (res / "build_receipt.json").write_text(json.dumps({"nvcc_version": "release 13.0, V13.0.88", "xp1_so_md5": "a" * 32, "vmm_so_md5": "b" * 32,
                                                        "sass_gate": {"pass": True, "errors": []}}))
    (res / "closure_receipts.json").write_text(json.dumps({"before": {"ok": True}, "after": {"ok": True}}))
    (res / "warm_receipt.json").write_text(json.dumps(fab_receipt("warm", 0, S.WARM_PROCESS_REPS, seed=seed)))
    for b in (1, 2):
        t0 = 1_000_000.0 + 100 * b
        rec = fab_receipt("measure", b, S.REPS, seed=seed, t0=t0, **kw)
        (res / f"raw_B{b}.json").write_text(json.dumps(rec))
        (res / f"window_B{b}.json").write_text(json.dumps(rec["window"]))
        fab_smi(res / f"smi_B{b}.csv", rec["window"]["start_epoch"], rec["window"]["end_epoch"], **({} if p4_ok else {"sm": 1620}))
    if with_profile:
        rec = fab_receipt("nsys", 0, S.NSYS_REPS, seed=seed, t0=1_000_300.0, dur=4.0)
        (res / "nsys_receipt.json").write_text(json.dumps(rec))
        (res / "window_nsys.json").write_text(json.dumps(rec["window"]))
        fab_smi(res / "smi_nsys.csv", rec["window"]["start_epoch"], rec["window"]["end_epoch"])
        fab_trace(res)
    return res
