"""FT-1 (full timing run) shared config: the files under test, the shapes, the judge profiles, score conversion.

CPU only (no torch import here). Used by ft1_drv.py (box), ft1_report.py and the unit tests (PC).
Files: the live board pins in h200/BOARD.json plus the decode candidate stack10 (windowB_draft_2026-10-31.md item 3).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BOARD = REPO / "h200" / "BOARD.json"
RESULTS = REPO / "h200" / "results" / "ft1"
JUDGE_HW = {"hbm_bytes_per_s": 4.8e12, "bf16_dense_flops_per_s": 989e12}   # = replica_core.JUDGE_HW = the reference SOL basis

# problem key -> (okc problem name, problem dir, board key, extra candidate files (label, path, md5 prefix))
PROBLEMS = {
    "decode": ("muse_decode_layer", "problems/decode_layer", "decode",
               [("stack10", "problems/decode_layer/stack/stack10/cand_stack10.py", "1c7a451e")]),
    "moe": ("muse_moe_w4a16", "problems/moe_w4a16", "moe", []),
    "attn": ("muse_attention_decode", "problems/attention_decode", "attention", []),
}
# P3 (ncu) shapes: 4 per problem (index into the scored list = TASK.md order). decode: d1 sliding, v1 sliding (T8),
# d16 sliding, d32 sliding (the four sk2 regimes T1 / T8 / T16 / T32); moe: bs 1 / 8 / 16 / 32 (TINY / TINY2 / MID / first
# WGS); attn: d1 full, d16 full, d32 full, v16 sliding (the four largest excess rows of the desk table)
# + decode idx 5 = d32 FULL layer (T3 2026-10-31, window B Option 2, Yannic t265u / KernelLab zzc: the desk phase split
# of decode comes from these reports, and the 4 above are all sliding)
NCU_SHAPES = {"decode": [0, 6, 2, 4, 5], "moe": [0, 3, 1, 2], "attn": [1, 3, 5, 8]}
NCU_TOP_N = 8          # P3 cap: kernels per shape and file, by excess (rule A) from P2; fixed before any data
NSYS_REPS = 24         # P2: graph replays per shape (>= 20)
P1_REPS = 100          # P1: timed replays per shape and side, per process
STAMP_SHAPES_DECODE = {"T1": 0, "T8": 6, "T16": 2}   # stamp_drv.py tags -> scored index (T2 / T4 are not judge shapes)


def md5(path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def board_entry(pkey: str) -> dict:
    return json.loads(BOARD.read_text())[PROBLEMS[pkey][2]]


def files(pkey: str) -> list[dict]:
    """[{label, path (repo-relative), md5 prefix, role 'board' | 'cand'}]: the board pin first."""
    b = board_entry(pkey)
    out = [{"label": b["label"], "path": b["file"], "md5": b.get("md5", ""), "role": "board",
            "sha256": b.get("sha256", "")}]
    for lab, p, m in PROBLEMS[pkey][3]:
        out.append({"label": lab, "path": p, "md5": m, "role": "cand", "sha256": ""})
    return out


def check_files(pkey: str) -> list[str]:
    """md5 / sha256 pins of every file under test -> list of problems (empty = OK)."""
    bad = []
    for f in files(pkey):
        p = REPO / f["path"]
        if not p.exists():
            bad.append(f"missing {f['path']}")
            continue
        if f["md5"] and not md5(p).startswith(f["md5"]):
            bad.append(f"md5 {md5(p)[:8]} != pinned {f['md5']} ({f['path']})")
        if f["sha256"] and hashlib.sha256(p.read_bytes()).hexdigest() != f["sha256"]:
            bad.append(f"sha256 mismatch ({f['path']})")
    return bad


def judge_profile(pkey: str) -> dict | None:
    """The board file's scored-run okc profile JSON (judge SOL, judge seeds, judge medians)."""
    for spec in board_entry(pkey).get("profile", "").split(";"):
        if spec.endswith(".json") and (REPO / spec).exists():
            return json.loads((REPO / spec).read_text())
    return None


def parse_shape(text: str) -> dict:   # = replica_core.parse_shape (no torch import)
    case = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        key, _, val = part.partition(" ")
        val = val.strip()
        for conv in (int, float):
            try:
                val = conv(val)
                break
            except ValueError:
                pass
        case[key] = val
    return case


def scored(pkey: str) -> list[dict]:
    """Scored shapes from TASK.md (= replica_core.parse_task), with 'idx', 'load', 'weight', '_floor_us'."""
    text = (REPO / PROBLEMS[pkey][1] / "TASK.md").read_text()
    row = re.compile(r"^\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*([\d.,]+)\s*µs\s*\|\s*$")
    out = []
    for line in text.splitlines():
        m = row.match(line)
        if m:
            c = parse_shape(m.group(2))
            c.update(load=m.group(1), weight=int(m.group(3)), _floor_us=float(m.group(4).replace(",", "")),
                     _text=m.group(2), idx=len(out))
            out.append(c)
    return out


def shape_tag(c: dict) -> str:
    """short tag: 'd1s', 'v16f', 'bs128' ..."""
    if "bs" in c:
        return f"bs{c['bs']}"
    ld = c["load"].split()
    return f"{ld[0][0]}{ld[1]}{c.get('layer', '?')[0]}"


def judge_cases(pkey: str) -> list[dict]:
    """scored() + the judge's case seed, SOL and median for the same shape from the board profile (matched by
    load + layer, i.e. TASK.md order)."""
    cs = scored(pkey)
    prof = judge_profile(pkey)
    if prof:
        for b in prof["benchmarks"]:
            bc = b["case"]
            for c in cs:
                if c["load"] == bc.get("load") and c.get("layer") == bc.get("layer"):
                    c["_judge_seed"] = int(bc["seed"])
                    c["_judge_sol_ns"] = float(b["speed_of_light_ns"])
                    c["_judge_median_ns"] = float(b["median_ns"])
                    c["_judge_sglang_ns"] = float(b["baseline_ns"])
                    c["_judge_ov_ns"] = float(b["replay_overhead"]["overhead_ns"])
    return cs


def score_pct_per_us(cases: list[dict], times_us: dict[int, float]) -> dict[int, float]:
    """Per shape: % of the problem score per us saved on that shape = 100 x weight / (nL x L_load), L_load = sum of
    weight x time over the load's shapes (TASK.md: the speedup is the geomean over loads of SGLang load time / ours,
    so d ln S = (1 / nL) x w dt / L_load). times_us: idx -> our time (judge convention: replay overhead subtracted)."""
    loads: dict[str, float] = {}
    for c in cases:
        loads[c["load"]] = loads.get(c["load"], 0.0) + c["weight"] * times_us[c["idx"]]
    nl = len(loads)
    return {c["idx"]: 100.0 * c["weight"] / (nl * loads[c["load"]]) for c in cases}
