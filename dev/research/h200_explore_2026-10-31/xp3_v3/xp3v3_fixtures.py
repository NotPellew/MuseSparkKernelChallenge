"""CPU-only FABRICATED data for the XP3 v3 tests (never used by the job): the v2 receipts/smi fixtures (pinned, reused) plus a v3-format nsys trace with
EVERY column the real `cuda_gpu_trace` CSV has (header and row shapes copied from the fetched H200 traces h200/results/f1_spans/*_nsys_cuda_gpu_trace.csv and
h200/results/ft2/bf16/n_cuda_gpu_trace.csv:40-41: a launch-less `[CUDA memset]` row with Bytes 0.000 and a Throughput that equals bytes/duration, then the
`(int)`-cast float-sum reduce_kernel row). Nothing here is a measurement."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "xp3_v2"
sys.path.insert(0, str(V2))
sys.path.insert(0, str(HERE))
import xp3v2_fixtures as f2  # noqa: E402
import xp3v2_spec as S  # noqa: E402

fab_receipt, fab_smi, ARM_GRID = f2.fab_receipt, f2.fab_smi, f2.ARM_GRID

REDUCE_NAME = ("void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::func_wrapper_t<float, "
               "at::native::sum_functor<float, float, float>::operator ()(at::TensorIterator &)::[lambda(float, float) (instance 1)]>, "
               "unsigned int, float, (int)4, (int)4>>(T3)")
READER_NAME = "void xp1::alu_stream<(int){u}, (int)0, (int)0, (int)0>(const int4 *, long long, unsigned int *)"
COLS = ["Start (ns)", "Duration (ns)", "CorrId", "GrdX", "GrdY", "GrdZ", "BlkX", "BlkY", "BlkZ", "Reg/Trd", "StcSMem (MB)", "DymSMem (MB)",
        "Bytes (MB)", "Throughput (MB/s)", "SrcMemKd", "DstMemKd", "Device", "Ctx", "GreenCtx", "Strm", "Name"]
REDUCE_AXES = (1, 528, 1, 512, 1, 1)           # source-derived for 67,108,864 floats on 132 SMs (xp3v3_nsys_report.reduce_config_1d)


def fab_trace(res: Path, *, flush_us=120.0, flush_sig=("memset", "reduce"), reduce_name=REDUCE_NAME, reduce_axes=REDUCE_AXES, reader_axes=None,
              memset_axes=None, memset_bytes="0.000", memset_semaphore_bytes=4, memset_other=None, device="NVIDIA H200 (0)", ctx="1", strm="7",
              blank=(), alt_stream_every=0, extra_op=None, drop_units=0, c_factor=1.0, reader_name=READER_NAME, grid=None, drop_flush=False):
    """blank = column names to blank in EVERY row; alt_stream_every=k puts every k-th reader on stream 8; memset_axes = 6-tuple of values (default all empty)"""
    grid = grid or ARM_GRID
    sched = S.expected_schedule(S.NSYS_REPS)
    doc = {"events": [{**e, "grid": ARM_GRID, "profiled_gross_us": 20.0} for e in sched], "reader_block": S.READER_BLOCK,
           "reader_arms": {str(u): {"grid": ARM_GRID} for u in S.READERS}, "reps": S.NSYS_REPS, "kinds": S.NSYS_KINDS}
    (res / "nsys_schedule.json").write_text(json.dumps(doc))
    rows, t, corr = [], 1_000_000.0, 1

    def row(name, dur_ns, axes=("", "", "", "", "", ""), other=("", "", ""), mb="", thr="", strm_=None):
        nonlocal t, corr
        r = [f"{t:.0f}", f"{dur_ns:.0f}", corr, *axes, *other, mb, thr, "Device" if name == "[CUDA memset]" else "", "", device, ctx, "",
             strm_ if strm_ is not None else strm, name]
        rows.append(r)
        t += dur_ns + 800
        corr += 1

    for i, e in enumerate(sched):
        if i < drop_units:
            continue
        if not drop_flush:
            if "memset" in flush_sig:
                dur = 1000.0
                row("[CUDA memset]", dur, axes=tuple(memset_axes) if memset_axes else ("",) * 6, other=tuple(memset_other) if memset_other else ("", "", ""),
                    mb=memset_bytes, thr=f"{memset_semaphore_bytes * 1e-6 / (dur * 1e-9):.3f}")
            if "reduce" in flush_sig:
                row(reduce_name, flush_us * 1e3, axes=reduce_axes, other=("54", "0.000", "0.002"))
            if "dtod" in flush_sig:
                row("[CUDA memcpy Device-to-Device]", 5000, mb="0.005")
        base = e["bytes"] / 4.0e12 * 1e9 + 3000
        dur = base * (c_factor if e["kind"] == "C" else 1.0)
        ax = reader_axes if reader_axes else (grid, 1, 1, S.READER_BLOCK, 1, 1)
        row(reader_name.format(u=e["U"]), dur, axes=ax, other=("32", "0.000", "0.000"),
            strm_="8" if alt_stream_every and i % alt_stream_every == 0 else None)
        t += 5000
    if extra_op:
        row(extra_op, 2000)
    cols = list(COLS)
    for r in rows:
        for b in blank:
            r[cols.index(b)] = ""
    with open(res / "nsys_cuda_gpu_trace.csv", "w", newline="") as f:
        f.write("Generating CSV data...\n")
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


def fab_result(res: Path, **kw):
    f2.fab_result(res, **kw)
    if kw.get("with_profile", True):
        fab_trace(res)
    return res
