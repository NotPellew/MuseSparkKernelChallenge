"""nsys `cuda_gpu_trace` CSV reader (the format of h200/results/s8d_nsys/s8d_T<k>_cuda_gpu_trace.csv, and the expected P2 format).

Expected input: `nsys stats --report cuda_gpu_trace --format csv` of a run that replays the CUDA graph N times with a flush
kernel (`_replica_flush`, or any name given as flush_pattern) before each replay.  Columns used: Start (ns), Duration (ns),
GrdX, Name.  Kernels between two flush kernels are one replay; replays whose kernel-name sequence differs from the first are
dropped; per-kernel numbers are medians over the kept replays.
"""
import csv
from pathlib import Path
import re

from .. import pdl
from ..model import KernelObs


def read_replays(path, flush_pattern="replica_flush"):
    rows = list(csv.DictReader(Path(path).read_text().splitlines()))
    reps, cur = [], None
    for r in rows:
        s, d = int(r["Start (ns)"]), int(r["Duration (ns)"])
        if re.search(flush_pattern, r["Name"]):
            cur = []
            reps.append(cur)
            continue
        if cur is not None:
            cur.append((s, s + d, r["Name"], int(r.get("GrdX") or 0)))
    reps = [sorted(x) for x in reps if x]
    return reps


def read_kernels(path, flush_pattern="replica_flush", pass_name="nsys"):
    """-> (kernels [KernelObs], span_us median, n_kept)"""
    reps = read_replays(path, flush_pattern)
    if not reps:
        raise ValueError(f"{path}: no replay found (flush pattern {flush_pattern!r})")
    names = [k[2] for k in reps[0]]
    kept = [r for r in reps if [k[2] for k in r] == names]
    med, span = pdl.median_over_replays([[(s, e) for s, e, _, _ in r] for r in kept])
    out = []
    for i, name in enumerate(names):
        out.append(KernelObs(name=name, pos=i, dur_us=med["dur"][i], excl_a_us=med["a"][i], excl_b_us=med["b"][i],
                             overlap_us=med["overlap"][i], gap_before_us=med["gap"][i], grid=kept[0][i][3],
                             source=f"{path}", pass_name=pass_name))
    return out, span, len(kept)
