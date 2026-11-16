#!/usr/bin/env python3
"""v29 stage 3 extension scorer for v2f (PREREG_m0e.md section 0; serving/m0e_v2f_20261115/DECISION_fable.md section 4;
serving/m0e_v2e_20261114/DECISION_fable_stoprule.md sections 5-6). Standard library only, on the box after the cleanup
(final_verdicts) and on the PC.

  python3 -I v2e_score.py --results DIR [--config dryrun.json]   -> 50_v2e/v2e_report.json, 50_v2e/V2E.md

Two verdicts, kept apart; every value derived here from the probe's raw records (box/v2e_probe.py), no derived summary
is read:
  EXTENSION (part of stage 3; exit 0 PASS, 1 FAIL, 3 INCOMPLETE, 7 INVALID): Q-N0, Q-N1, Q-N2, Q-N3 (v2f's four plants on
     H), v2e's three plants on G (H6), Q-N4, Q-N5, B1, B2, K1, K2, M1 on every item and case, plus "no false fallback".
     Every plant has three outcomes (H4): CAUGHT; NOT CAUGHT (FAIL: it had an effect and d stayed under the bound); NO
     EFFECT (INVALID: it changed fewer rows than its declared minimum, or its output equals the clean output bit for bit,
     or a field is missing). Precedence: INVALID > FAIL > INCOMPLETE > PASS.
  SPEED (never changes an exit code): per-rep paired ratios over the three blocks. Each block's clock state is FLAT,
     COMMON THROTTLE or invalid (Fable's stop-rule call 6.3). INCOMPLETE > INVALID > STOP (Q-STOP) > GO (Q-S0..Q-S3) >
     BETWEEN; under COMMON THROTTLE a STOP whose miss is smaller than the clock deficit is BETWEEN.
  Report only: Q-N6 (v2e's N1 / N2 for G on U at 16,384), L / H on S, D / G on U, M at every shape, the crossover, each
  plant's margin, times with the mean busy clock and the capped share, the nsys tables.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import statistics
import sys
from pathlib import Path

PKT = Path(__file__).resolve().parents[1]
REPO = PKT.parents[1]
MAN = PKT / "manifest"
CFG = {"shapes": [4096, 8192, 12288, 16384], "rule_shapes": [8192, 16384], "sets": ["U", "S", "Z", "R"], "num_sets": ["U", "S", "Z"],
       "warm": 2, "reps": 7, "b_replays": 200, "b_shapes": [8192, 16384], "b_set": "S", "k1": [[8192, 2000], [16384, 300]],
       "k2_T": 16384, "m1_T": 16384, "z_routes": 2048, "crossover_T": 16384, "crossover_routes": [512, 1024, 2048, 4096],
       "nsys_shapes": [8192, 16384], "nsys_sets": ["S", "U"], "nsys_reps": 3, "items": None, "standin": None}
ARMS = ("L", "G", "H", "G2", "D")
BLOCKS = [("time_b1", ["L", "G", "H", "G2", "D"]), ("time_b2", ["H", "G2", "D", "L", "G"]), ("time_b3", ["D", "L", "G", "H", "G2"])]
ARMS_BY_SET = {"U": ("L", "G", "D"), "S": ("L", "G", "H"), "Z": ("G", "H"), "A": ("G", "H")}
CHUNK, JOB, MAX_ROWS, N_LOCAL = 384, 64, 24576, 32
# the pre-registered numbers (v2f DECISION 4.3-4.5; the stop-rule call 6)
QS0_U, QS0_S, QS1_D, QS2_16K, QS2_8K, QS3_MAX, QSTOP = 1.60, 1.25, 0.03, 1.15, 1.05, 1.03, 1.05
QN1_D, QN1_ROW, QN2_D, QN3_D, QN5_SHARE = 1.25, 1.5, 2.5, 25.0, 0.5
M1_BOUND = {"S": 900_000_000, "A": 900_000_000, "U": 450_000_000}
B2_D = 2.0**-10
PLANTS_G = ("pos_shift", "ybuf_zero", "slot_swap")
PLANTS_H = ("wscratch", "pos_hot", "gs2_gate_up", "kshuffle")
PLANT_MIN = 64
HOT_MIN = 2048   # v2f's DECODE_ONCE_MIN_ROUTES: an expert with at least this many routes in a pass is decoded once (arm H)
MIN_ROUTES = {"G": None, "G2": None, "H": HOT_MIN, "D": 1}   # each arm's min_routes (box/v2e_probe.py V2E.arm)
AA_BAND, BLOCK_BAND, THROTTLE_MIN = 0.02, 0.02, 0.90
SW_POWER_CAP, NOT_SLOWDOWN = 0x4, 0x1 | 0x2 | 0x100   # nvidia-smi clocks_event_reasons (p4_validity.py's table)
MD5_RE = re.compile(r"[0-9a-f]{32}")
ORDER = ["INVALID", "FAIL", "INCOMPLETE", "PASS"]
CODES = {"PASS": 0, "FAIL": 1, "INCOMPLETE": 3, "INVALID": 7}
P4_PATH = REPO / "dev/research/timing_table/tools/p4_validity.py"


def read_json(p: Path):
    try:
        v = json.loads(p.read_text())
        return v if isinstance(v, dict) else None
    except (OSError, ValueError):
        return None


def dig(obj, *keys):
    """obj[k1][k2]..., or None as soon as a level is not a dict (a malformed record never crashes the scorer)."""
    for k in keys:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(k)
    return obj


def is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def items():
    return CFG["items"] or json.loads((MAN / "items_ext.json").read_text())["items"]


def special():
    d = json.loads((MAN / "items_ext.json").read_text())
    return d["k_item"], d["nsys_item"]


def md5_map(rel: str) -> dict:
    return {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in (PKT / rel).read_text().splitlines() if "  " in ln}


def expected_trees() -> tuple:
    patched = md5_map("manifest/tree_m0e.md5")
    base = md5_map("manifest/base_297e54fd.md5")
    return {k: base.get(k) for k in patched}, patched


def chunk_rows(T) -> list:
    return [min(CHUNK, T - a) for a in range(0, T, CHUNK)]


def regroup_rows(counts) -> int:
    return sum(JOB * math.ceil(c / JOB) for c in counts)


class Book:
    """Findings by class; the verdict is the first class (by precedence) that has one."""

    def __init__(self, order):
        self.order, self.f = order, {k: [] for k in order}

    def add(self, cls, msg):
        self.f[cls].append(msg)

    def verdict(self, default):
        return next((k for k in self.order if self.f[k]), default)


def pair_ok(p) -> bool:
    """A pair record's raw values are well formed and consistent with each other."""
    return (isinstance(p, dict) and all(is_num(p.get(k)) for k in ("num", "den", "rowmax")) and all(is_int(p.get(k)) for k in
            ("rows", "b_zero_rows", "b_zero_rows_a_nonzero", "nonfinite_a", "nonfinite_b", "rowmax_token"))
            and isinstance(p.get("bits_equal"), bool) and p["num"] >= 0 and p["den"] > 0 and p["rowmax"] >= 0
            and p["nonfinite_a"] >= 0 and p["nonfinite_b"] >= 0
            and 0 <= p["b_zero_rows"] <= p["rows"] and 0 <= p["b_zero_rows_a_nonzero"] <= p["b_zero_rows"]
            and 0 <= p["rowmax_token"] < p["rows"] and (not p["bits_equal"] or p["num"] == 0))


def d(p) -> float:
    return math.sqrt(p["num"] / p["den"])


def stage(results: Path, name: str):
    return read_json(results / "50_v2e" / name / "run" / f"stage_{name.split('_')[0]}.json")


def common_problems(rec, name, cfg_file, trees, book: Book) -> bool:
    if rec is None:
        book.add("INCOMPLETE", f"{name}: no readable stage record")
        return False
    ok = True
    if not all(k in rec for k in ("verdict", "stopped", "config_file", "cfg", "tree_files")):   # v27: absent is not None
        book.add("INCOMPLETE", f"{name}: the record lacks its identity fields")
        return False
    if rec.get("verdict") != "DONE" or rec.get("stopped") is not None:
        book.add("INCOMPLETE", f"{name}: not completed ({rec.get('verdict')}, stopped={rec.get('stopped')}, {str(rec.get('error'))[:120]})")
        ok = False
    rc = rec.get("cfg") if isinstance(rec.get("cfg"), dict) else {}
    if rec.get("config_file") != cfg_file or not all(k in rc for k in CFG) or {k: rc.get(k) for k in CFG} != CFG:
        book.add("INVALID", f"{name}: its configuration is not this scorer's ({rec.get('config_file')!r})")
        ok = False
    if rec.get("tree_files") != trees:
        book.add("INVALID", f"{name}: the patch-touched files as imported are not this arm's tree")
        ok = False
    return ok


def is_md5(v) -> bool:
    return isinstance(v, str) and MD5_RE.fullmatch(v) is not None


def case_sets(T) -> list:
    """The routing sets the stock stage writes at T (box/v2e_probe.py case_sets): A only at K2's and M1's shape."""
    return list(CFG["sets"]) + (["A"] if T in (CFG["k2_T"], CFG["m1_T"]) else [])


def input_names() -> list:
    out = [f"x_{T}" for T in CFG["shapes"]]
    for it in items():
        for T in CFG["shapes"]:
            for rs in case_sets(T):
                out += [f"ids_{it['tag']}_{T}_{rs}", f"tw_{it['tag']}_{T}_{rs}"]
    return out


def written_md5(stock, key):
    """The md5 the stock stage recorded for an input (inputs) or for one of its M outputs (m_<item>_<T>_<set>)."""
    if key.startswith("m_"):
        n = key[2:]
        return dig(stock, "items", n.split("_")[0], "cases", n, "md5")
    return dig(stock, "inputs", key)


def provenance(stock, name, rec, need: set, book: Book):
    """v27 B2: the stage read exactly its derived read set, each input with the bytes the stock stage wrote. A missing or
    malformed loaded map, a missing or malformed digest, or a read outside the set is INCOMPLETE (never PASS or GO); a
    digest that differs from the written one is INVALID."""
    loaded = rec.get("loaded")
    if not isinstance(loaded, dict):
        book.add("INCOMPLETE", f"{name}: no record of the inputs it read (loaded)")
        return
    missing, extra = sorted(need - set(loaded)), sorted(set(loaded) - need)
    if missing:
        book.add("INCOMPLETE", f"{name}: no digest for inputs it reads: {missing[:3]} ({len(missing)})")
    if extra:
        book.add("INCOMPLETE", f"{name}: digests of inputs outside its derived read set: {extra[:3]} ({len(extra)})")
    for k in sorted(need & set(loaded)):
        v, src = loaded[k], written_md5(stock, k)
        if not (is_md5(v) and is_md5(src)):
            book.add("INCOMPLETE", f"{name}: input {k}: a digest is missing or malformed (read {str(v)[:40]!r}, written {str(src)[:40]!r})")
        elif v != src:
            book.add("INVALID", f"{name}: input {k} read with md5 {v} but written as {src}")


def stage_checks(results: Path, cfg_file, book: Book):
    """v27 B3: the stock and num records' identity (tree, the stock stage's WGS package and layers), configuration,
    completion and input provenance, for the extension and for speed / S3 alike (each with its own book). Returns
    (stock, num, both complete)."""
    stock_tree, patched_tree = expected_trees()
    stock, num = stage(results, "stock"), stage(results, "num")
    s_ok = common_problems(stock, "stock", cfg_file, stock_tree, book)
    n_ok = common_problems(num, "num", cfg_file, patched_tree, book)
    if stock is not None:
        if stock.get("wgs_package_present") is not False:
            book.add("INVALID", "stock: the WGS package is importable: not the stock tree")
        missing = [n for n in input_names() if not is_md5(dig(stock, "inputs", n))]
        if missing:
            book.add("INCOMPLETE", f"stock: inputs not written: {missing[:3]} ({len(missing)})")
        for it in items():
            lay = dig(stock, "items", it["tag"], "layer")
            if not isinstance(lay, dict):
                book.add("INCOMPLETE", f"{it['tag']}: the stock record or its layer record is missing")
            elif lay.get("fast") is not False:
                book.add("INVALID", f"{it['tag']}: the stock stage's layer is not stock")
    if stock is not None and num is not None:
        provenance(stock, "num", num, reads_num(num), book)
    return stock, num, s_ok and n_ok


def stock_counts(stock, tag, T, rs):
    c = dig(stock, "items", tag, "routes", f"{tag}_{T}_{rs}")
    return c if isinstance(c, list) and len(c) == N_LOCAL and all(is_int(v) and v >= 0 for v in c) else None


def launches(r) -> list:
    """The launches of one pass of r rows, as run_regrouped makes them: [a, min(a + 384, r)) in order."""
    return [min(CHUNK, r - a) for a in range(0, r, CHUNK)]


def g_path_ok(rows, counts, plan_rows=None) -> bool:
    """G's launch rows: one pass of sum_e 64 ceil(n_e / 64) rows; or, for a split call (plan_rows: each pass's rows, at
    least two), the passes' launches in order, every pass within the cap, all passes holding the routes."""
    if not (isinstance(rows, list) and rows and all(is_int(r) and 0 < r <= CHUNK and r % JOB == 0 for r in rows) and counts):
        return False
    want = regroup_rows(counts)
    if plan_rows is None or plan_rows == [want]:
        return want <= MAX_ROWS and rows == launches(want)
    return (isinstance(plan_rows, list) and len(plan_rows) >= 2 and all(is_int(r) and 0 < r <= MAX_ROWS and r % JOB == 0 for r in plan_rows)
            and sum(counts) <= sum(plan_rows) <= sum(counts) + (JOB - 1) * N_LOCAL * len(plan_rows)
            and rows == [x for r in plan_rows for x in launches(r)])


def m_cases() -> list:
    """(T, set) of the stock M outputs the stock stage writes (box/v2e_probe.py stage_stock)."""
    out = [(T, rs) for T in CFG["shapes"] for rs in case_sets(T) if (T in CFG["rule_shapes"] and rs in CFG["num_sets"]) or rs == "A"]
    return out


def reads_num(num) -> set:
    """Every input the num stage reads (box/v2e_probe.py stage_num), derived from the sealed configuration: x at its shapes;
    per item that took the fast path the cases' routes and stock M outputs (U, S, Z at every rule shape; A at K2's
    shape), M1's routes (S, A, U); for the K / B item B1's routes and B2's M outputs (set S) and K1's routes (S and U)."""
    xs = set(CFG["rule_shapes"]) | set(CFG["b_shapes"]) | {T for T, _ in CFG["k1"]} | {CFG["k2_T"], CFG["m1_T"]}
    need = {f"x_{T}" for T in xs}
    k_item = special()[0]
    for it in items():
        tag = it["tag"]
        if dig(num, "items", tag, "layer", "fast") is not True:
            continue

        def io(T, rs, m=False):
            need.update({f"ids_{tag}_{T}_{rs}", f"tw_{tag}_{T}_{rs}"} | ({f"m_{tag}_{T}_{rs}"} if m else set()))

        for T in CFG["rule_shapes"]:
            for rs in CFG["num_sets"]:
                io(T, rs, m=True)
        io(CFG["k2_T"], "A", m=True)
        for rs in ("S", "A", "U"):
            io(CFG["m1_T"], rs)
        if tag == k_item:
            for T in CFG["b_shapes"]:
                io(T, CFG["b_set"], m=True)
            for T, _ in CFG["k1"]:
                io(T, "S")
                io(T, "U")
    return need


def reads_time(rec) -> set:
    """Every input a timing block reads: x at every shape; per item whose two loads took the fast path, its routes of every
    timing set at every shape."""
    need = {f"x_{T}" for T in CFG["shapes"]}
    for it in items():
        tag = it["tag"]
        if all(dig(rec, "layers", tag, a, "fast") is True for a in ("L", "G2")):
            need |= {f"{k}_{tag}_{T}_{rs}" for k in ("ids", "tw") for T in CFG["shapes"] for rs in CFG["sets"]}
    return need


def hot_ok(h, want_hot: bool) -> bool:
    """An arm's decode-once record, well formed. want_hot: the three kernels ran (decode_experts, gate_up_silu, down_gain)
    and some pass chose a hot expert; else none of them ran (Q-S1: "launches no decode or GEMM kernel"). The hot lists are
    every decode_once_experts result, including a pass that then splits and drops its choice (the halves recount: v2f's
    R8), so an idle arm may list hot experts that never ran; partial kernel counts are malformed."""
    if not (isinstance(h, dict) and all(is_int(h.get(k)) and h[k] >= 0 for k in ("decode", "gate_up", "down"))
            and isinstance(h.get("hot"), list) and all(isinstance(x, list) and all(is_int(e) for e in x) for x in h["hot"])):
        return False
    ran = h["decode"] > 0 and h["gate_up"] > 0 and h["down"] > 0 and any(h["hot"])
    idle = h["decode"] == h["gate_up"] == h["down"] == 0
    return ran if want_hot else idle


def want_hot(counts, arm) -> list:
    """The local experts a one-pass call of the arm decodes once (v2f's decode_once_experts): routed, at least min_routes."""
    mr = MIN_ROUTES[arm]
    return [] if mr is None else [e for e, c in enumerate(counts) if c > 0 and c >= mr]


def one_pass_ok(p, counts, arm, plan=True) -> bool:
    """A one-pass call's path for G / G2 / H / D (v2f's _regroup_pass): its hot experts are exactly want_hot, the cold plan
    regroups every other route in one pass of at most MAX_ROWS rows, launched in 384-row steps, and the decode-once kernels
    ran iff an expert is hot. plan: the record also holds the plan (num's cases: plan_rows, plan_calls)."""
    if not (isinstance(p, dict) and isinstance(counts, list)):
        return False
    h, want = p.get("hot"), want_hot(counts, arm)
    cold = regroup_rows([0 if e in want else c for e, c in enumerate(counts)])
    if not (hot_ok(h, bool(want)) and h["hot"] == [want] and cold <= MAX_ROWS and p.get("launch_rows") == launches(cold)):
        return False
    return not plan or (p.get("plan_rows") == [cold] and p.get("plan_calls") == 1)


def split_ok(p) -> bool:
    """A call's plan record, split or not: plan_calls passes, each within MAX_ROWS, launched in order in 384-row steps."""
    pr = p.get("plan_rows") if isinstance(p, dict) else None
    return (isinstance(pr, list) and len(pr) >= 1 and p.get("plan_calls") == len(pr) and all(is_int(x) and 0 <= x <= MAX_ROWS for x in pr)
            and p.get("launch_rows") == [x for r in pr for x in launches(r)])


# --------------------------------------------------------------------------------------------- the extension (4.4-4.5)
def score_extension(results: Path, cfg_file) -> dict:
    book = Book(ORDER)
    stock, num, complete = stage_checks(results, cfg_file, book)
    if stock is None or num is None:
        return {"status": book.verdict("PASS"), "findings": book.f, "checked": {}, "plants": {}, "qn6": {}, "k2_hot": {}}
    k_item = special()[0]
    checked, plants, qn6, k2_hot = {"cases": 0, "items": 0}, {}, {}, {}
    nitems = num.get("items") if isinstance(num.get("items"), dict) else {}
    for it in items():
        tag = it["tag"]
        rec = nitems.get(tag)
        if not isinstance(rec, dict) or not isinstance(rec.get("layer"), dict):
            book.add("INCOMPLETE", f"{tag}: no num record")
            continue
        lay = rec["layer"]
        if lay.get("fast") is not True or lay.get("eligible") is not True:
            book.add("FAIL", f"{tag}: the real layer was not admitted on the fast path (false fallback): fast={lay.get('fast')}, "
                             f"eligible={lay.get('eligible')}")
            continue
        checked["items"] += 1
        qn5_rules(book, tag, rec.get("qn5"))
        qn0_rules(book, tag, rec.get("qn0"))
        cases = rec.get("cases") if isinstance(rec.get("cases"), dict) else {}
        for T in CFG["rule_shapes"]:
            for rs in CFG["num_sets"]:
                if case_rules(book, f"{tag} {T} {rs}", cases.get(f"{T}_{rs}"), stock_counts(stock, tag, T, rs), T, rs, plants, qn6):
                    checked["cases"] += 1
        T = CFG["k2_T"]
        k2 = rec.get("k2")
        if case_rules(book, f"{tag} K2 {T} A", k2, stock_counts(stock, tag, T, "A"), T, "A", plants, qn6):
            k2_hot[tag] = hot_ok(dig(k2, "arms", "H", "hot"), True)   # report only (Fable 4.5 K2, R8)
            pc = dig(k2, "arms", "H", "plan_calls")
            if not is_int(pc):
                book.add("INCOMPLETE", f"{tag} K2: no plan-pass count")
            elif pc < 2:
                book.add("FAIL", f"{tag} K2: all-local routing completed without the split (plan passes {pc})")
        m1 = rec.get("m1") if isinstance(rec.get("m1"), dict) else {}
        for rs, bound in M1_BOUND.items():
            m = m1.get(rs)
            if not (isinstance(m, dict) and all(is_int(m.get(k)) and m[k] >= 0 for k in ("allocated_before", "max_allocated", "allocated_after"))
                    and m["max_allocated"] >= max(m["allocated_before"], m["allocated_after"])):
                book.add("INCOMPLETE", f"{tag} M1 {rs}: no consistent memory record")
            elif m["max_allocated"] - m["allocated_before"] > bound:
                book.add("FAIL", f"{tag} M1 {rs}: peak growth {m['max_allocated'] - m['allocated_before']} B > {bound} B")
    b_rules(book, num, "b1", stock_ok=False)
    b_rules(book, num, "b2", stock_ok=True)
    k1 = num.get("k1") if isinstance(num.get("k1"), dict) else {}
    for arm, rs in (("H", "S"), ("G", "U")):
        for T, n in CFG["k1"]:
            r = dig(k1, arm, str(T))
            if not (isinstance(r, dict) and r.get("arm") == arm and r.get("calls") == n and r.get("inputs") == 2
                    and isinstance(r.get("mismatch_calls"), list) and len(r["mismatch_calls"]) == 2
                    and all(is_int(v) and v >= 0 for v in r["mismatch_calls"]) and is_int(r.get("nonfinite_ref"))
                    and isinstance(r.get("refs_differ"), bool)):
                book.add("INCOMPLETE", f"K1 {arm} {rs} {T}: no complete soak record ({str(r)[:120]})")
            elif not r["refs_differ"]:
                book.add("INVALID", f"K1 {arm} {rs} {T}: its two inputs gave identical outputs: the alternation tests nothing (H7)")
            elif sum(r["mismatch_calls"]) or r["nonfinite_ref"]:
                book.add("FAIL", f"K1 {arm} {rs} {T}: {r['mismatch_calls']} of {n} queued calls per input differ from their synced "
                                 f"reference (nonfinite in the references: {r['nonfinite_ref']})")
    if k_item not in nitems:
        book.add("INCOMPLETE", f"the K / B item {k_item} has no record")
    if not complete:
        book.add("INCOMPLETE", "a stage record is not complete")
    return {"status": book.verdict("PASS"), "findings": book.f, "checked": checked, "plants": plants, "qn6": qn6, "k2_hot": k2_hot}


def qn5_rules(book, tag, q):
    if not (isinstance(q, dict) and is_num(q.get("regroup_bound")) and is_num(q.get("decode_once_bound"))
            and isinstance(q.get("check_decode"), str) and isinstance(q.get("regroup_failed"), list)
            and isinstance(q.get("decode_once_failed"), list) and all(k in q for k in ("regroup", "decode_once"))):
        book.add("INCOMPLETE", f"{tag} Q-N5: no load-time check record ({str(q)[:120]})")
        return
    if q["regroup_failed"] or q["decode_once_failed"]:
        book.add("FAIL", f"{tag} Q-N5: a load-time check failed in this process: {str(q['regroup_failed'] + q['decode_once_failed'])[:160]}")
    if q["check_decode"] != "decode:exact":
        book.add("FAIL", f"{tag} Q-N5: check_decode gave {q['check_decode'][:120]!r}, not decode:exact")
    for k, bk in (("regroup", "regroup_bound"), ("decode_once", "decode_once_bound")):
        v = q[k]
        if v is None and isinstance(q.get(k + "_rejected"), str):
            book.add("FAIL", f"{tag} Q-N5: the {k} statistic was rejected: {q[k + '_rejected'][:120]}")
        elif not (is_num(v) and v >= 0 and q[bk] > 0):
            book.add("INCOMPLETE", f"{tag} Q-N5: the {k} statistic is missing or malformed")
        elif not v <= QN5_SHARE * q[bk]:
            book.add("FAIL", f"{tag} Q-N5: the {k} statistic {v:.4g} > half its bound {QN5_SHARE * q[bk]:.4g}")


def qn0_rules(book, tag, q):
    banks = ("gate_up", "down")
    if not (isinstance(q, dict) and q.get("experts") == N_LOCAL and isinstance(q.get("prmt"), bool)
            and all(isinstance(dig(q, b, "mismatch_experts"), list) for b in banks)):
        book.add("INCOMPLETE", f"{tag} Q-N0: no decoder record ({str(dig(q, 'error') or q)[:120]})")
        return
    if not q["prmt"]:
        book.add("INCOMPLETE", f"{tag} Q-N0: the layer is not prmt, so its hot experts never take the decoder")
        return
    bad = {b: q[b]["mismatch_experts"] for b in banks if q[b]["mismatch_experts"]}
    if bad:
        book.add("FAIL", f"{tag} Q-N0: decode_experts differs from the checkpoint's dequant for experts {bad}")


def plant_rule(book, where, kind, p, ref_pair, ref_key, clean_key, plants):
    """H4: CAUGHT (d >= 25 x the reference distance), NOT CAUGHT (FAIL), NO EFFECT (INVALID: fewer changed rows than the
    declared minimum, or the output equal to the clean output bit for bit, or a field missing)."""
    ok = (isinstance(p, dict) and is_int(p.get("changed")) and is_int(p.get("calls")) and p.get("min") == PLANT_MIN
          and p.get("arm") == clean_key.removeprefix("vs") and pair_ok(p.get(clean_key)) and pair_ok(p.get(ref_key)))
    if not ok:
        plants[f"{where} {kind}"] = "NO EFFECT"
        book.add("INVALID", f"{where} {kind}: NO EFFECT (a field is missing or malformed: the harness, not the patch)")
        return
    if p["changed"] < PLANT_MIN or p["calls"] < 1 or p[clean_key]["bits_equal"] or p[clean_key]["num"] == 0:
        plants[f"{where} {kind}"] = "NO EFFECT"
        book.add("INVALID", f"{where} {kind}: NO EFFECT (changed {p['changed']} < {PLANT_MIN}, or its output equals the clean "
                            f"output bit for bit: the harness, not the patch)")
        return
    dd, bound = d(p[ref_key]), QN3_D * d(ref_pair)
    plants[f"{where} {kind}"] = {"status": "CAUGHT" if dd >= bound else "NOT CAUGHT", "d": dd, "bound": bound,
                                 "margin": dd / d(ref_pair) if d(ref_pair) > 0 else None, "changed": p["changed"]}
    if not dd >= bound:
        book.add("FAIL", f"{where} {kind}: NOT CAUGHT: d {dd:.4g} < {QN3_D} x {d(ref_pair):.4g} although it changed {p['changed']} rows")


def case_rules(book, where, c, counts, T, rs, plants, qn6) -> bool:
    """One numerics case: raw consistency, shared references, paths, then Q-N1, Q-N2, Q-N4 and the plants."""
    if isinstance(c, dict) and isinstance(c.get("patch_error"), str):
        book.add("FAIL", f"{where}: the patched node raised on a valid input: {c['patch_error'][:160]}")
        return False
    if not isinstance(c, dict) or "error" in c:
        book.add("INCOMPLETE", f"{where}: no case record ({str(dig(c, 'error'))[:120]})")
        return False
    arms = ARMS_BY_SET[rs]
    P = c.get("pairs") if isinstance(c.get("pairs"), dict) else {}
    want = ["GM", "GG"] + (["HM", "HG", "HH"] if "H" in arms else []) + (["LM", "GL", "LL"] if "L" in arms else []) + (["DG"] if "D" in arms else [])
    A = c.get("arms") if isinstance(c.get("arms"), dict) else {}
    if (not all(pair_ok(P.get(k)) and P[k]["rows"] == T for k in want) or set(A) != set(arms) or counts is None or c.get("counts") != counts
            or not all(P[k]["num"] == 0 and P[k]["bits_equal"] is True for k in want if k in ("GG", "HH", "LL"))):
        book.add("INCOMPLETE", f"{where}: a pair or arm record is missing, malformed or inconsistent, or its route counts differ from "
                               "the stock stage's")
        return False
    pl = c.get("plants") if isinstance(c.get("plants"), dict) else {}
    expect = (PLANTS_G if rs in ("U", "S") else ()) + (PLANTS_H if rs in ("S", "Z") else ())
    if set(pl) != set(expect):
        book.add("INCOMPLETE", f"{where}: the plants recorded are {sorted(pl)}, not {sorted(expect)}")
        return False
    groups = {"M": {k: P[k] for k in ("GM", "HM", "LM") if k in P}, "G": {k: P[k] for k in ("GG", "HG", "DG") if k in P},
              "L": {k: P[k] for k in ("LL", "GL") if k in P}, "H": {k: P[k] for k in ("HH",) if k in P}}
    for kind, p in pl.items():
        if isinstance(p, dict):
            for key, g in (("vsG", "G"), ("vsL", "L"), ("vsH", "H")):
                if pair_ok(p.get(key)):
                    groups[g][f"{kind}.{key}"] = p[key]
    bad = next((b for b in (shared_ref(g) for g in groups.values() if len(g) > 1) if b), None)
    if bad:
        book.add("INCOMPLETE", f"{where}: pairs sharing a reference disagree on it ({bad})")
        return False
    for arm in arms:
        a = A[arm]
        if not (isinstance(a, dict) and isinstance(a.get("launch_rows"), list) and isinstance(a.get("plan_rows"), list)
                and is_int(a.get("plan_calls"))):
            book.add("INCOMPLETE", f"{where}: arm {arm}'s path record is missing")
            return False
    if "L" in arms and not (A["L"]["launch_rows"] == chunk_rows(T) and A["L"]["plan_rows"] == [] and A["L"]["plan_calls"] == 0):
        book.add("INVALID", f"{where}: L did not take v2d's chunk loop alone (its launches, or a regroup plan)")
        return False
    if rs != "A":   # one pass at the rule shapes: every arm's path exactly (hot experts, cold plan, launches, kernels)
        for arm in (a for a in arms if a != "L"):
            if not one_pass_ok(A[arm], counts, arm):
                book.add("INVALID", f"{where}: {arm} did not take its one-pass path (hot experts {want_hot(counts, arm)}, the cold plan "
                                    "and its launches, the decode-once kernels iff an expert is hot)")
                return False
    else:           # K2: all-local routing splits; G regroups alone; whether H decodes in a pass is report only (Fable R8)
        g, hh = A["G"], A["H"]
        if not (split_ok(g) and g_path_ok(g["launch_rows"], counts, g["plan_rows"]) and hot_ok(g.get("hot"), False) and not any(g["hot"]["hot"])):
            book.add("INVALID", f"{where}: G did not take the regrouped launches alone (or it decoded or chose an expert)")
            return False
        if not split_ok(hh):
            book.add("INVALID", f"{where}: H's plan and launches are not one consistent (split) plan")
            return False
        if not (hot_ok(hh.get("hot"), True) or hot_ok(hh.get("hot"), False)):
            book.add("INCOMPLETE", f"{where}: H's decode-once record is malformed")
            return False
    z = c.get("zero") if isinstance(c.get("zero"), dict) else {}
    for arm in (a for a in arms if a != "L"):
        zr = z.get(arm)
        if not (isinstance(zr, dict) and all(is_int(zr.get(k)) and zr[k] >= 0 for k in ("tokens_no_local", "rows_not_plus_zero", "nonfinite"))
                and zr["tokens_no_local"] == P["GM"]["b_zero_rows"]):
            book.add("INCOMPLETE", f"{where}: {arm}'s zero-route record is missing, or M's zero rows are not the tokens without a local route")
            return False
        if zr["nonfinite"] or zr["rows_not_plus_zero"]:
            book.add("FAIL", f"{where} Q-N4: {arm}: nonfinite {zr['nonfinite']}, tokens without a local route not +0: {zr['rows_not_plus_zero']}")
    gm = P["GM"]
    if any(P[k]["nonfinite_b"] for k in ("GM",)) or gm["nonfinite_a"]:
        book.add("INVALID", f"{where}: G or M has nonfinite values: the comparison base is unusable")
    if "H" in arms and rs in ("S", "Z"):
        hm, hg = P["HM"], P["HG"]
        if not d(hm) <= QN1_D * d(gm):
            book.add("FAIL", f"{where} Q-N1: d(H, M) {d(hm):.4g} > {QN1_D} x d(G, M) {d(gm):.4g}")
        if not hm["rowmax"] <= QN1_ROW * gm["rowmax"]:
            book.add("FAIL", f"{where} Q-N1: rowmax(H, M) {hm['rowmax']:.4g} > {QN1_ROW} x rowmax(G, M) {gm['rowmax']:.4g}")
        if not d(hg) <= QN2_D * d(gm):
            book.add("FAIL", f"{where} Q-N2: d(H, G) {d(hg):.4g} > {QN2_D} x d(G, M) {d(gm):.4g}")
    if rs == "A" and not d(P["HG"]) <= QN2_D * d(gm):
        book.add("FAIL", f"{where} K2: d(H, G) {d(P['HG']):.4g} > {QN2_D} x d(G, M) {d(gm):.4g} on all-local routing")
    if "D" in arms and not d(P["DG"]) <= QN2_D * d(gm):
        book.add("FAIL", f"{where} Q-N2: d(D, G) {d(P['DG']):.4g} > {QN2_D} x d(G, M) {d(gm):.4g}")
    if rs == "U" and T == CFG["rule_shapes"][-1]:   # Q-N6, report only: v2e's N1 / N2 for G
        lm = P["LM"]
        qn6[where] = {"N1_d": d(gm) <= QN1_D * d(lm), "N1_rowmax": gm["rowmax"] <= QN1_ROW * lm["rowmax"], "N2": d(P["GL"]) <= QN2_D * d(lm),
                      "d_GM": d(gm), "d_LM": d(lm), "d_GL": d(P["GL"])}
    for kind in expect:
        if kind in PLANTS_G:   # v2e's N3 on G: d(G_defect, L) >= 25 x d(L, M); H3 against clean G
            plant_rule(book, where, kind, pl[kind], P["LM"], "vsL", "vsG", plants)
        else:                  # v2f's Q-N3 on H: d(H_defect, G) >= 25 x d(G, M); H3 against clean H
            plant_rule(book, where, kind, pl[kind], gm, "vsG", "vsH", plants)
    return True


SHARED = ("den", "rows", "b_zero_rows", "nonfinite_b")   # what a pair's statistics say about its reference alone


def shared_ref(pairs: dict):
    """v27 B1: pairs computed against one reference must agree exactly on everything that depends on the reference alone
    (its FP64 sum of squares, rows, zero rows and nonfinite count). None, or what disagrees."""
    first = next(iter(pairs))
    for name, p in pairs.items():
        for k in SHARED:
            if pairs[first][k] != p[k]:
                return f"{first}.{k} {pairs[first][k]} vs {name}.{k} {p[k]}"
    return None


def b_rules(book, num, key, *, stock_ok):
    rec = num.get(key) if isinstance(num.get(key), dict) else {}
    if stock_ok:
        lay = dig(num, "b2_layer")
        if not (isinstance(lay, dict) and lay.get("fast") is False and lay.get("eligible") is True):
            book.add("INCOMPLETE", f"B2: the forced-stock layer is not stock and eligible ({str(lay)[:120]})")
            return
    for T in CFG["b_shapes"]:
        r = rec.get(str(T))
        name = key.upper()
        if not (isinstance(r, dict) and all(is_int(r.get(k)) for k in ("segments", "breaks", "replays"))
                and isinstance(r.get("mismatch_replays"), list) and len(r["mismatch_replays"]) == 3
                and all(is_int(v) and v >= 0 for v in r["mismatch_replays"])):
            book.add("INCOMPLETE", f"{name} {T}: no complete record ({str(dig(r, 'error'))[:120]})")
            continue
        nums, den = r.get("replay_num"), r.get("ref_den")
        if not (isinstance(nums, list) and len(nums) == r["replays"] and all(is_num(v) and v >= 0 for v in nums)
                and isinstance(den, list) and len(den) == 3 and all(is_num(v) and v > 0 for v in den)
                and (sum(r["mismatch_replays"]) != 0 or all(v == 0 for v in nums))):
            book.add("INCOMPLETE", f"{name} {T}: the replay distances are missing, malformed, or inconsistent with the bit counts")
            continue
        aa = r.get("eager_aa")
        if not (isinstance(aa, list) and len(aa) == 3 and all(pair_ok(p) and p["rows"] == T for p in aa)):
            book.add("INCOMPLETE", f"{name} {T}: the eager A/A pairs (the reference norms' second reading) are missing or malformed")
            continue
        bad = next((f"input {i}: ref_den {den[i]} vs eager A/A den {p['den']}" for i, p in enumerate(aa) if den[i] != p["den"]), None)
        if bad:   # v27 B1: the bound divides by ref_den; it must be the reference's own norm
            book.add("INCOMPLETE", f"{name} {T}: the reference norms disagree ({bad})")
            continue
        if r["replays"] != CFG["b_replays"]:
            book.add("INCOMPLETE", f"{name} {T}: {r['replays']} replays, not {CFG['b_replays']}")
        elif r["segments"] != 2 or r["breaks"] != 1:
            book.add("FAIL", f"{name} {T}: {r['segments']} segments and {r['breaks']} breaks, not 2 and 1")
        elif key == "b1" and sum(r["mismatch_replays"]) != 0:   # the fast path: bit identity
            book.add("FAIL", f"{name} {T}: {r['mismatch_replays']} replays per input not bit-identical to the eager forward")
        elif key == "b2":   # stock inside the node: every replay within the plumbing bound of its eager forward
            worst = max(math.sqrt(v / den[i % 3]) for i, v in enumerate(nums))
            if not worst <= B2_D:
                book.add("FAIL", f"{name} {T}: a replay's d to the eager forward {worst:.3g} > 2^-10")


# --------------------------------------------------------------------------------------------- speed (4.3, the stop-rule call 6.3)
def p4_module():
    spec = importlib.util.spec_from_file_location("p4_validity", P4_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clock_state(path: Path) -> dict:
    """A timing block's clock state (Fable's stop-rule call 6.3): FLAT (p4_validity's gate passes); COMMON THROTTLE (the only
    slowdown bit is sw_power_cap, the memory clock is constant, the mean busy SM clock is at least 90 % of the maximum busy
    SM clock); otherwise INVALID. Busy = utilisation above 0 %, at least MIN_BUSY samples (p4_validity's)."""
    mod = p4_module()
    if not path.exists():
        return {"state": "MISSING"}
    v = mod.verdict(path)
    rows = mod.parse(path)
    busy = [r for r in rows if r[3] > mod.MIN_UTIL]
    out = {"p4": v.get("verdict"), "n_busy": len(busy)}
    if v.get("verdict") == "VALID":
        return {**out, "state": "FLAT", "deficit": 0.0, "capped_share": 0.0}
    if len(busy) < mod.MIN_BUSY:
        return {**out, "state": "INVALID", "why": "too few busy samples"}
    slow = {r[2] & ~NOT_SLOWDOWN for r in busy}
    sm, mem = [r[0] for r in busy], [r[1] for r in busy]
    mean_sm, max_sm = sum(sm) / len(sm), max(sm)
    out.update(mean_busy_sm=mean_sm, max_busy_sm=max_sm, capped_share=sum(1 for r in busy if r[2] & SW_POWER_CAP) / len(busy),
               deficit=1 - mean_sm / max_sm if max_sm > 0 else 1.0)
    if slow <= {0, SW_POWER_CAP} and min(mem) == max(mem) and max_sm > 0 and mean_sm >= THROTTLE_MIN * max_sm:
        return {**out, "state": "COMMON THROTTLE"}
    return {**out, "state": "INVALID", "why": f"slowdown bits {sorted(hex(b) for b in slow if b)}, memory clock {min(mem):g}-{max(mem):g}, "
                                              f"mean busy SM {mean_sm:.0f} of {max_sm:.0f} MHz"}


def median(v):
    return statistics.median(v) if v else None


def paired(ms, a, b) -> list:
    """Per-rep paired ratios a / b of one cell (the arms next to each other in a rep)."""
    return [x / y for x, y in zip(ms[a], ms[b])]


def score_speed(results: Path, cfg_file) -> dict:
    book = Book(["INCOMPLETE", "INVALID"])
    stock, num, _ = stage_checks(results, cfg_file, book)   # v27 B3: speed reads the stock and num records too
    patched_tree = expected_trees()[1]
    pool, per_block, clocks, hot_u = {}, {}, {}, {}
    pairs = (("L", "G"), ("H", "G"), ("G", "H"), ("G", "G2"), ("L", "H"), ("D", "G"))
    for name, order in BLOCKS:
        rec = stage(results, name)
        common_problems(rec, name, cfg_file, patched_tree, book)
        if rec is None:
            continue
        provenance(stock or {}, name, rec, reads_time(rec), book)
        if rec.get("order") != order:
            book.add("INVALID", f"{name}: order {rec.get('order')} is not the sealed {order}")
        cs = clock_state(results / "50_v2e" / name / "clk.csv")
        clocks[name] = cs
        if cs["state"] not in ("FLAT", "COMMON THROTTLE"):
            book.add("INVALID", f"{name}: the clock state is {cs['state']} ({cs.get('why', cs.get('p4'))})")
        cells = rec.get("cells") if isinstance(rec.get("cells"), dict) else {}
        layers = rec.get("layers") if isinstance(rec.get("layers"), dict) else {}
        for it in items():
            tag = it["tag"]
            lay = layers.get(tag)
            if not (isinstance(lay, dict) and all(isinstance(lay.get(a), dict) and lay[a].get("fast") is True for a in ("L", "G2"))):
                book.add("INCOMPLETE", f"{name} {tag}: its two loads are not both on the fast path")
                continue
            for rs in CFG["sets"]:
                for T in CFG["shapes"]:
                    w = f"{name} {tag} {rs} {T}"
                    c = cells.get(f"{tag}|{rs}|{T}")
                    counts = stock_counts(stock or {}, tag, T, rs)
                    if not isinstance(c, dict):
                        book.add("INCOMPLETE", f"{w}: no cell")
                        continue
                    ms = c.get("ms") if isinstance(c.get("ms"), dict) else {}
                    paths = c.get("paths") if isinstance(c.get("paths"), dict) else {}
                    bc = c.get("bcg") if isinstance(c.get("bcg"), dict) else {}
                    if not all(isinstance(ms.get(a), list) and len(ms[a]) == CFG["reps"] and all(is_num(x) and x > 0 for x in ms[a]) for a in ARMS):
                        book.add("INCOMPLETE", f"{w}: timing samples missing or not positive")
                        continue
                    if counts is None or c.get("counts") != counts:
                        book.add("INVALID", f"{w}: the cell's route counts are not the stock stage's")
                        continue
                    hot_h = dig(paths, "H", "hot")
                    if (dig(paths, "L", "launch_rows") != chunk_rows(T)
                            or not all(one_pass_ok(paths.get(a), counts, a, plan=False) for a in ("G", "G2", "D"))
                            or (rs != "U" and not one_pass_ok(paths.get("H"), counts, "H", plan=False))):
                        book.add("INVALID", f"{w}: a wrong path (L not the chunk loop; G, G2, D or, off U, H not its one-pass path: hot "
                                            "experts, cold launches, decode-once kernels)")
                        continue
                    if not all(isinstance(bc.get(a), dict) and is_int(bc[a].get("segments")) and is_int(bc[a].get("breaks"))
                               and bc[a]["segments"] == 2 and bc[a]["breaks"] == 1 for a in ("G", "G2", "H", "D")):
                        book.add("INVALID", f"{w}: a breakable graph is not 2 segments around 1 break")
                        continue
                    if rs == "U":   # Q-S1's launch part: H on U decodes nothing (a malformed record is INCOMPLETE, not a STOP)
                        if not (hot_ok(hot_h, False) or hot_ok(hot_h, True)):
                            book.add("INCOMPLETE", f"{w}: H's decode-once record is malformed")
                            continue
                        q1_cell = T in CFG["rule_shapes"]   # v30 (Sol's v29 B1): Q-S1 reads the rule shapes only
                        if q1_cell:
                            hot_u[f"{name}|{tag}|{T}"] = hot_ok(hot_h, False)
                        if (hot_ok(hot_h, False) or not q1_cell) and not one_pass_ok(paths.get("H"), counts, "H", plan=False):
                            book.add("INVALID", f"{w}: H did not take the regrouped one-pass path" + ("" if q1_cell else
                                                " (a report-only shape: a path error, not a Q-S1 STOP)"))
                            continue
                    for a, b in pairs:
                        r = paired(ms, a, b)
                        pool.setdefault((T, rs, a, b), []).extend(r)
                        per_block.setdefault((T, rs, a, b, name), []).extend(r)
    s = {f"{T}_{rs}_{a}/{b}": median(v) for (T, rs, a, b), v in pool.items()}
    blk = {f"{T}_{rs}_{a}/{b}_{n}": median(v) for (T, rs, a, b, n), v in per_block.items()}
    throttled = [c for c in clocks.values() if c.get("state") == "COMMON THROTTLE"]
    deficit = max((c["deficit"] for c in throttled), default=0.0)
    big, small = CFG["rule_shapes"][-1], CFG["rule_shapes"][0]
    rule_cells = {(big, "U", "L", "G"), (big, "S", "L", "G"), (small, "U", "H", "G"), (big, "U", "H", "G"), (big, "S", "G", "H"),
                  (small, "S", "G", "H"), (big, "Z", "H", "G")}
    need = [f"{T}_{rs}_{a}/{b}" for T, rs, a, b in sorted(rule_cells)] + [f"{T}_{rs}_G/G2" for T, rs, _, _ in sorted(rule_cells)]
    if any(s.get(k) is None for k in need):
        book.add("INCOMPLETE", f"no ratio for {[k for k in need if s.get(k) is None][:4]}")
    else:
        for T, rs, a, b in sorted(rule_cells):
            aa = s[f"{T}_{rs}_G/G2"]
            if abs(aa - 1) > AA_BAND:
                book.add("INVALID", f"A/A {T} {rs}: median G / G2 = {aa:.4f}, outside +-{AA_BAND:.0%}")
            if throttled:
                vals = [blk.get(f"{T}_{rs}_{a}/{b}_{n}") for n, _ in BLOCKS]
                mid = median([v for v in vals if v is not None])
                if None in vals or any(abs(v / mid - 1) > BLOCK_BAND for v in vals):
                    book.add("INVALID", f"{T} {rs} {a}/{b}: under COMMON THROTTLE the three blocks' ratios {vals} are not within "
                                        f"{BLOCK_BAND:.0%} of their median")
    if not hot_u:
        book.add("INCOMPLETE", "Q-S1: no record of H's decode-once calls on U")
    pre = book.verdict(None)
    rules = {}
    verdict = pre
    if pre is None:
        r = lambda T, rs, a, b: s[f"{T}_{rs}_{a}/{b}"]  # noqa: E731
        rules["Q-S0"] = r(big, "U", "L", "G") >= QS0_U and r(big, "S", "L", "G") >= QS0_S
        q1_launch = all(hot_u.values())
        q1_ratio = all(abs(r(T, "U", "H", "G") - 1) <= QS1_D for T in (small, big))
        rules["Q-S1"] = q1_launch and q1_ratio
        rules["Q-S2"] = r(big, "S", "G", "H") >= QS2_16K and r(small, "S", "G", "H") >= QS2_8K
        rules["Q-S3"] = r(big, "Z", "H", "G") <= QS3_MAX
        # Q-STOP; under COMMON THROTTLE a ratio condition that misses by less than the clock deficit is not a STOP
        miss_stop = (QSTOP - r(big, "S", "G", "H")) / QSTOP
        miss_q1 = max(abs(r(T, "U", "H", "G") - 1) - QS1_D for T in (small, big))
        miss_q3 = (r(big, "Z", "H", "G") - QS3_MAX) / QS3_MAX
        stops = {"G/H < 1.05 on S at 16384": miss_stop > deficit, "Q-S1 launches": not q1_launch, "Q-S1 ratio": miss_q1 > deficit,
                 "Q-S3": miss_q3 > deficit}
        rules["Q-STOP"] = {k: v for k, v in stops.items() if v}
        rules["Q-STOP_near"] = {"G/H < 1.05": 0 < miss_stop <= deficit, "Q-S1 ratio": 0 < miss_q1 <= deficit, "Q-S3": 0 < miss_q3 <= deficit}
        verdict = "STOP" if rules["Q-STOP"] else ("GO" if all(rules[k] for k in ("Q-S0", "Q-S1", "Q-S2", "Q-S3")) else "BETWEEN")
    m = {}
    for it in items():
        tm = dig(stock, "items", it["tag"], "timing")
        for k, v in (tm.items() if isinstance(tm, dict) else ()):
            if isinstance(v, dict) and isinstance(v.get("ms"), list):
                m.setdefault(k, []).extend(x for x in v["ms"] if is_num(x))
    report_rows = {"L/H on S": {T: s.get(f"{T}_S_L/H") for T in CFG["rule_shapes"]}, "D/G on U": {T: s.get(f"{T}_U_D/G") for T in CFG["rule_shapes"]}}
    return {"status": verdict, "findings": book.f, "s": s, "per_block": blk, "rules": rules, "clocks": clocks, "deficit": deficit,
            "report_rows": report_rows, "M_median_ms": {k: median(v) for k, v in m.items()},
            "crossover": dig(stage(results, "nsys"), "crossover")}


# --------------------------------------------------------------------------------------------- report
def nsys_tables(results: Path) -> list:
    d = results / "50_v2e" / "nsys"
    out = []
    for p in sorted(d.glob("stats*_cuda_gpu_kern_sum.csv")) + sorted(d.glob("stats*_nvtx_sum.csv")):
        rows = [ln for ln in p.read_text(errors="replace").splitlines() if ln.strip()]
        out += ["", f"**{p.name}** (report only, first 25 rows)", ""] + [f"    {ln[:180]}" for ln in rows[:26]]
    return out


def report(results: Path, cfg_file) -> dict:
    ext, speed = score_extension(results, cfg_file), score_speed(results, cfg_file)
    return {"part": "v2e stage 3 extension", "results": str(results), "config_file": cfg_file, "extension": ext, "speed": speed,
            "exit": CODES[ext["status"]]}


def report_md(rep: dict) -> str:
    e, s = rep["extension"], rep["speed"]
    f = lambda v: "" if v is None else f"{v:.4f}"  # noqa: E731
    out = ["# v30 stage 3 extension for v2f (box/v2e_score.py)", "", f"**EXTENSION (stage 3): {e['status']}**  (cases evaluated: "
           f"{e['checked'].get('cases')}, items: {e['checked'].get('items')})", "",
           f"**SPEED: {s['status']}**  rules {s.get('rules')}; clock deficit {s.get('deficit')}; clocks "
           f"{ {k: v.get('state') for k, v in (s.get('clocks') or {}).items()} }", ""]
    for name, book in (("extension", e["findings"]), ("speed", s["findings"])):
        for k, v in book.items():
            out += [f"- {name} {k}: {x}" for x in v[:40]]
    out += ["", "| T | set | L/G | H/G | G/H | G/G2 (A/A) | L/H | D/G |", "|---|---|---|---|---|---|---|---|"]
    for T in CFG["shapes"]:
        for rs in CFG["sets"]:
            r = lambda a, b: f(s["s"].get(f"{T}_{rs}_{a}/{b}"))  # noqa: E731
            out.append(f"| {T} | {rs} | {r('L', 'G')} | {r('H', 'G')} | {r('G', 'H')} | {r('G', 'G2')} | {r('L', 'H')} | {r('D', 'G')} |")
    lh = s.get("report_rows", {}).get("L/H on S", {})
    out += ["", f"L / H on S (report, the stop-rule call 5.4): {lh}" + ("; below 1.00 at "
            + ", ".join(str(T) for T, v in lh.items() if v is not None and v < 1.0) + ": v2f is still slower than v2d on a hot rank there"
            if any(v is not None and v < 1.0 for v in lh.values()) else "")]
    out += [f"D / G on U (report): {s.get('report_rows', {}).get('D/G on U')}", f"M median ms (report): {s.get('M_median_ms')}",
            f"Crossover (report): {s.get('crossover')}", f"Q-N6 (report, v2e's N1 / N2 for G on U at 16,384): {e.get('qn6')}",
            f"K2 (report): H took the decode-once path on all-local routing: {e.get('k2_hot')}",
            f"A/A G / G2 per block (report, Sol's v29 N1; the gate reads the pooled median): {({k: v for k, v in (s.get('per_block') or {}).items() if '_G/G2_' in k})}",
            f"Plants (H4, report of each outcome and margin): {e.get('plants')}"]
    out += nsys_tables(Path(rep["results"]))
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--config", default="")
    a = ap.parse_args()
    if a.config:   # the local dry run only
        CFG.update({k: v for k, v in json.loads(Path(a.config).read_text()).items() if k in CFG})
    res = a.results.resolve()
    if not res.is_dir():
        print("usage: --results must be a directory", file=sys.stderr)
        return 2
    rep = report(res, a.config or None)
    out = res / "50_v2e"
    out.mkdir(parents=True, exist_ok=True)
    (out / "v2e_report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    (out / "V2E.md").write_text(report_md(rep))
    print(f"V2E EXTENSION {rep['extension']['status']} (exit {rep['exit']}); SPEED {rep['speed']['status']}")
    return rep["exit"]


if __name__ == "__main__":
    sys.exit(main())
