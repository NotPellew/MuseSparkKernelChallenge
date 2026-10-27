"""Shared helpers for the 2026-10-28 H200 dev session drivers (h200/dev1028/).

Everything judge-like comes from h200/replica_core.py: the same weights (reference.generate_weights with its seed),
the same inputs (reference.generate_input with the replica's stable seeds and case_fields), the same cold-L2 flush
(a read of a buffer larger than L2) and the same CUDA-graph replay. This module only adds what the drivers share:

  * the results directory (default h200/results/dev1028/<item>/, override OKC_DEV1028_OUT) -- `remote_dev.sh fetch`
    brings it back;
  * the case lists (TASK.md scored shapes through replica_core.Problem, or explicit shape strings);
  * Run: problem + weights + candidate side + a captured graph on a static input (the replica's capture);
  * the ncu CSV reader / replay splitter used by o3b and o5b (rows are in launch order and every replay starts
    with the replica's `_replica_flush` kernel, so that row is the replay delimiter);
  * a plain table printer for the "short summary table" every driver ends with.

No submission imports this file, and nothing here touches okc.
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
H200 = HERE.parent
REPO = H200.parent
sys.path.insert(0, str(H200))
import replica_core as rc  # noqa: E402

DEV1028 = "dev1028"
FLUSH_NAME = "_replica_flush"  # replica_core.Timer's L2 flush kernel: one per timed replay

# The five projection layers of both the bf16 problem and the decode layer (problems/*/reference.py: (N, K)).
PROJECTIONS = {
    "qkv_gate": (2304, 8192),
    "o": (8192, 1024),
    "pooler": (4096, 8192),
    "unpooler": (8192, 4096),
    "router": (256, 8192),
}
DECODE_UNPOOL_SLICE = 1024  # decode T <= 8 computes this GPU's 1024-row slice of the unpooler
N_EXPERTS_LOCAL = 32
D_EXPERT = 4096
NVFP4_BYTES = 0.5 + 1 / 16  # NVFP4 codes + one E4M3 scale per 16 values


def log(*a):
    print(*a, flush=True)


def out_dir(item: str | None = None) -> Path:
    """Where a driver writes its outputs: <OKC_DEV1028_OUT or h200/results/dev1028>[/<item>]."""
    base = Path(os.environ.get("OKC_DEV1028_OUT") or (REPO / "h200" / "results" / DEV1028))
    d = base / item if item else base
    d.mkdir(parents=True, exist_ok=True)
    return d


def rel(path) -> str:
    """Repo-relative path for the summary lines (the README commands are repo-relative)."""
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def table(rows: list[list], headers: list[str], aligns: str = "") -> str:
    """Fixed-width table; `aligns` is one char per column ('l' / 'r')."""
    cols = len(headers)
    a = [(aligns[i] if i < len(aligns) else ("r" if i else "l")) for i in range(cols)]
    txt = [[("" if v is None else str(v)) for v in r] for r in rows]
    w = [max(len(headers[i]), *(len(r[i]) for r in txt)) if txt else len(headers[i]) for i in range(cols)]
    fmt = lambda r: "  ".join((c.rjust(w[i]) if a[i] == "r" else c.ljust(w[i])) for i, c in enumerate(r))  # noqa: E731
    out = [fmt(headers), fmt(["-" * w[i] for i in range(cols)])]
    out += [fmt(r) for r in txt]
    return "\n".join(out)


def expected_moe_bytes(experts_touched: int) -> tuple[float, float]:
    """(W13 MB, W2 MB) of an NVFP4 expert pair at 0.5625 B/elem (codes + one scale per 16 values)."""
    one13 = 2 * D_EXPERT * D_EXPERT * NVFP4_BYTES
    one2 = 1 * D_EXPERT * D_EXPERT * NVFP4_BYTES
    return experts_touched * one13 / 2 ** 20, experts_touched * one2 / 2 ** 20


def case_bytes(case: dict, layer: str, lskc: bool = False, t: int = 1) -> float:
    """Expected weight MB of one projection at this case's tokens (lskc: 12-bit planes = 0.75 x BF16)."""
    n, k = PROJECTIONS[layer]
    if layer == "unpooler" and t <= 8:
        n = DECODE_UNPOOL_SLICE
    elem = 4 if layer == "router" else 2
    mb = n * k * elem / 2 ** 20
    return mb * 0.75 if lskc else mb


class Run:
    """One problem's weights + the candidate under test, built the way judge_replica.py builds them."""

    def __init__(self, problem: str, cand: str, role: str = "candidate", clone_weights: bool | None = None,
                 no_sandbox: bool = False):
        self.env = rc.gpu_env()
        small = self.env["mem_gb"] < 40
        self.prob = rc.Problem(problem, small_weights=small)
        t0 = time.time()
        self.weights = self.prob.make_weights(self.prob.scored()) if self.prob.has_weights else None
        if self.weights is not None:
            import torch
            torch.cuda.synchronize()
        self.weights_s = time.time() - t0
        if clone_weights is None:
            clone_weights = self.env["mem_gb"] >= 40
        sandbox = None if no_sandbox else rc.sandbox_dir("okc_dev1028_")
        t0 = time.time()
        self.side = rc.Side(role, Path(cand).resolve(), "submission", self.prob, self.weights, sandbox,
                            clone_weights=clone_weights)
        self.build_s = time.time() - t0
        self.cand = Path(cand).resolve()
        log(f"[{role}] {self.prob.name} {rel(self.cand)}: gpu={self.env['gpu']} ({self.env['sms']} SMs, "
            f"{self.env.get('l2_mb')} MB L2, cc {self.env['cc']}) import {self.side.import_s:.1f}s prepare "
            f"{self.side.prepare_s:.1f}s weights {self.weights_s:.1f}s")
        if not self.env["is_h200"]:
            log(f"[{role}] NOTE: {self.env['gpu']} is not an H200 SXM -- numbers are tooling/correctness only")

    def case(self, spec: str, load: str = "o") -> dict:
        """TASK.md shape string -> case dict with a load tag and weight 1 (replica_core.parse_shape)."""
        c = rc.parse_shape(spec)
        c.setdefault("load", load)
        c.setdefault("weight", 1)
        return c

    def scored(self) -> list[dict]:
        return [dict(c) for c in self.prob.scored()]

    def data(self, case: dict, seed: int):
        import torch
        d = self.prob.make_input(case, seed, self.weights)
        static = rc.clone_data(d)
        return d, static

    def capture(self, static):
        """Warm up on a side stream, then capture one call of the static input (replica_core.capture)."""
        return rc.capture(lambda: self.side.call(static))

    def check(self, pristine, out, static) -> tuple[bool, str]:
        try:
            return self.prob.check(pristine, out, static, self.weights)
        except Exception as e:  # noqa: BLE001
            return False, rc.fmt_exc(e, 300)

    def replay_us(self, timer, graph, reps: int = 5) -> float:
        vals = [timer.time_graph(graph) / 1e3 for _ in range(reps)]
        return statistics.median(vals)


# ------------------------------------------------------------------------------------------------ ncu exports
def read_ncu_raw(path) -> list[dict]:
    """`ncu --csv --page raw --print-units base` -> one dict per kernel result (h200/ncu_summary.py's reader)."""
    sys.path.insert(0, str(H200))
    import ncu_summary
    return ncu_summary.read_ncu_raw(Path(path))


def num(v):
    try:
        return float(str(v).replace(",", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return None


def split_replays(rows: list[dict]) -> list[list[dict]]:
    """Group ncu rows by replay: every timed replay starts with the replica's flush kernel (one per replay)."""
    groups, cur = [], None
    for r in rows:
        name = r.get("Kernel Name", "")
        if FLUSH_NAME in name:
            cur = []
            groups.append(cur)
            continue
        if cur is not None:
            cur.append(r)
    return [g for g in groups if g]


def ncu_row(r: dict) -> dict:
    """The metrics O3b/O5b ask for, out of one raw ncu row (base units: ns, byte)."""
    dur = num(r.get("gpu__time_duration.sum"))
    rd = num(r.get("dram__bytes_read.sum"))
    wr = num(r.get("dram__bytes_write.sum"))
    lts = num(r.get("lts__t_bytes.sum"))
    grid = r.get("Grid Size") or r.get("launch__grid_size")
    return {
        "kernel": r.get("Kernel Name", "?"),
        "grid": grid,
        "dur_us": round(dur / 1e3, 3) if dur else None,
        "dram_read_mb": round(rd / 2 ** 20, 2) if rd is not None else None,
        "dram_write_mb": round(wr / 2 ** 20, 2) if wr is not None else None,
        "dram_tbps": round(rd / dur / 1e3, 3) if rd and dur else None,
        "dram_pct": num(r.get("dram__throughput.avg.pct_of_peak_sustained_elapsed")),
        "dram_sum_tbps": round(num(r.get("dram__bytes.sum.per_second")) / 1e12, 3)
        if num(r.get("dram__bytes.sum.per_second")) else None,
        "lts_mb": round(lts / 2 ** 20, 2) if lts is not None else None,
        "lts_over_dram": round(lts / rd, 3) if lts and rd else None,
    }


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text())
