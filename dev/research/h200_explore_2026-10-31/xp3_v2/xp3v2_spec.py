"""XP3 v2 fixed experiment schema (single source for run / analyze / nsys report / tests). Sealed by md5 in MD5SUMS.
No logic besides naming helpers: every number here is part of the pre-registration (XP3V2_PREREG.md)."""
from __future__ import annotations

SCHEMA = "xp3v2.1"
DATASETS = ["zeros", "random", "judge_bf16"]
SIZES = [("o_bf16", 16777216), ("qkv_bf16", 37748736), ("pooler_bf16", 67108864)]   # bytes read (prefix of one 64 MiB buffer)
SIZE_NAMES = [s for s, _ in SIZES]
SIZE_BYTES = dict(SIZES)
NMAX = 67108864                       # 4096 x 8192 BF16 judge pooler weight = one 64 MiB buffer per allocation
READERS = [4, 8]                      # U of the pinned XP1 N=0 / MIX 0 / TAG 0 stream reader
KINDS = ["O1", "O2", "C"]             # ordinary, ordinary twin (A/A), compressible request
REPS = 100                            # measured samples per series per block (finite count enforced)
WARM_ROUNDS = 3                       # discarded rounds per cell before sampling
WARM_PROCESS_REPS = 8                 # the throwaway warm-up process
NSYS_KINDS = ["O1", "C"]
NSYS_REPS = 60                        # profiled replays per (cell, kind)
FLUSH_BYTES = 256 * 1024 * 1024
L2_UPPER_BYTES = 64 * 1024 * 1024     # upper bound on L2 capacity: a flush kernel faster than (FLUSH-L2)/HBM peak cannot have read 256 MiB
FLOOR_BPS = 4.8e12                    # TASK.md floor basis; an ORDINARY arm below bytes/FLOOR_BPS is INVALID (gross >= kernel >= floor)
BAND = 0.03                           # C vs O1 gross-ratio band
AA_BAND = 0.015                       # O2 vs O1 gross-ratio noise band
BOOT = 2000
BOOT_SEED = 20261031
DATA_SEED = 20261031
CLOCK_SM_MHZ = 1830
CLOCK_MEM_MHZ = 3201
P4_MIN_BUSY = 10
P4_MAX_GAP_S = 0.6
SMI_QUERY = "timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,power.draw,utilization.gpu"
SMI_PERIOD_MS = 100
SLOWDOWN_MASK = 0x4 | 0x8 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400
SMS_EXPECTED = 132
READER_BLOCK = 512


def series_names():
    return [f"U{u}_{k}" for u in READERS for k in KINDS]


def cell_keys():
    return [f"{ds}/{s}" for ds in DATASETS for s in SIZE_NAMES]


def engage_cells():
    """positive-control cells: zeros at the two sizes that exceed the smallest plane (v1 prereg rule), both readers"""
    return [(f"zeros/{s}", u) for s in ("qkv_bf16", "pooler_bf16") for u in READERS]


def order_for(rep: int, block: int, names: list) -> list:
    """balanced AB/BA: reps 2k and 2k+1 are one pair (one forward, one reverse); block 1 starts forward, block 2 starts reverse"""
    return list(names) if (rep + block - 1) % 2 == 0 else list(names)[::-1]


def expected_schedule(reps: int = NSYS_REPS) -> list:
    """the exact order of profiled replays (identity fields only): cell-major (dataset, size, U), `reps` rounds, arm order alternating"""
    ev = []
    for ds in DATASETS:
        for sname, nb in SIZES:
            for u in READERS:
                for r in range(reps):
                    for kind in (NSYS_KINDS if r % 2 == 0 else NSYS_KINDS[::-1]):
                        ev.append({"i": len(ev), "cell": f"{ds}/{sname}", "dataset": ds, "size": sname, "bytes": nb, "U": u,
                                   "kind": kind, "rep": r})
    return ev
