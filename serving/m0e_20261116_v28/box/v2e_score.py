#!/usr/bin/env python3
"""v26 stage 3 extension scorer (PREREG_m0e.md section 0.X; DECISION_fable.md sections 4.3-4.6). Standard library only, on
the box after the cleanup (final_verdicts) and on the PC.
v27 (Sol's v26 QA, B1-B3; PREREG section 0, v27): records that share a reference must agree on its statistics before N1-N3
and B2 are applied (B1); every stage's input digests are required for its whole derived read set, not only for the keys
present (B2); speed and S3 validate the stock and num records' identity, configuration, completion and provenance (B3).
v28 (Fable's v27 design call, DECISION_fable_v27.md section 8; erratum E-D): one precondition per item, shared by every
reader of its records: S3 accepts an item's dispatch records only if num's layer record for it says fast, the condition
under which reads_num requires the item's digests, so the read set and S3 cannot disagree about an item.

  python3 -I v2e_score.py --results DIR [--config dryrun.json]   -> 50_v2e/v2e_report.json, 50_v2e/V2E.md

Two verdicts, kept apart; every value derived here from the probe's raw records (box/v2e_probe.py), no derived summary
is read:
  EXTENSION (part of stage 3; exit 0 PASS, 1 FAIL, 3 INCOMPLETE, 7 INVALID): N1-N5 (4.4), B1-B2 (4.5), K1-K2 and M1
     (4.6) on every item and case, plus "no false fallback": an extension item whose real layer is not admitted FAILS
     (as Part B's held-out items do). Precedence: INVALID (the arms did not see the same inputs, trees or configuration)
     > FAIL (any rule evaluated and broken) > INCOMPLETE (a record or a case missing, malformed or inconsistent) > PASS.
  SPEED (4.3; never changes an exit code): s(T, set) = median of every L sample / median of every G sample (8 items,
     3 blocks, reps). INCOMPLETE (missing) > INVALID (a block's P4 clock log not VALID, the A/A arm outside +-2 % at
     T >= 8192, a wrong path, unequal inputs) > STOP (S-STOP) > GO (S1 and S2 and S3) > BETWEEN.
  M at every shape, the crossover per routing set, eager G against the graph replay, and the nsys tables are report only.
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
CFG = {"shapes": [753, 3012, 4096, 6144, 8192, 8704, 12288, 16384], "sets": ["U", "S", "R"], "num_shapes": [8192, 16384],
       "num_sets": ["U", "S"], "dispatch_shapes": [753, 3012, 4096, 6144, 8192, 8704, 12288, 16384], "warm": 2, "reps": 7,
       "b_replays": 200, "b_shapes": [8192, 16384], "k1": [[8192, 2000], [16384, 300]], "k2_T": 16384, "m1_T": 16384,
       "nsys_shapes": [8192, 16384], "nsys_sets": ["U", "S"], "nsys_reps": 5, "items": None, "standin": None}
BLOCKS = [("time_b1", ["L", "G", "L2"]), ("time_b2", ["G", "L2", "L"]), ("time_b3", ["L2", "L", "G"])]   # a 3 x 3 Latin square
T_BIG = 8192   # the patch's rule: num_tokens * top_k >= 4 * 64 * 256 (DECISION_fable.md section 1.3)


def small_t():   # S3: the chunk loop (sealed: 753, 3012, 4096, 6144)
    return [T for T in CFG["dispatch_shapes"] if T < T_BIG]


def big_t():     # S2 and S3: the node (sealed: 8192, 8704, 12288, 16384)
    return [T for T in CFG["shapes"] if T >= T_BIG]

CHUNK, JOB, MAX_ROWS, N_LOCAL = 384, 64, 24576, 32
# the pre-registered numbers (DECISION_fable.md section 4; PREREG section 0.X)
S1_U, S1_S, S2_MIN, STOP_U, STOP_S, AA_BAND = 1.60, 1.25, 0.97, 1.30, 1.10, 0.02
N1_D, N1_ROW, N2_D, N3_D, N5_SHARE, N5_BOUND = 1.25, 1.5, 2.5, 25.0, 0.5, 2.0**-4
B2_D = 2.0**-10   # T3 2026-11-14: stock Marlin is not bit-repeatable; a plumbing bound (PREREG section 0.X, 4.5)
# M1 (T3 2026-11-14): the v2e builder's analytic peak transient bytes of one regrouped call at 16,384 tokens, per routing
# set, x 1.10, capped at 600,000,000 B. None until the frozen design gives them: M1 is then INCOMPLETE, and the seal refuses.
# The v2e builder's analytic bounds on one regrouped call's peak transient bytes at 16,384 tokens, with the caller's out
# allocated before the window (serving/m0e_v2e_20261114/REPORT.md section 4b, packet MD5SUMS 4d083708): U, any uniform
# realisation with rows <= 24,576 (its analytic peak at seed 7: 405,456,384); A, all-local, 8 passes of 2,048 tokens
# (analytic peak 305,284,096). T3 2026-11-14 13:40 UTC: the bound is 1.10 x these, i.e. 446,595,635 and 335,880,934 B.
M1_ANALYTIC = {"U": 405_996_032, "A": 305_346_304}
M1_CAP = 600_000_000


def m1_bound(rs):
    a = M1_ANALYTIC.get(rs)   # integer bytes; 1.10 x a rounded down (T3's values), in exact integer arithmetic
    return None if a is None else min(a * 11 // 10, M1_CAP)
DEFECTS = ("pos_shift", "ybuf_skip", "slot_swap")
# v27 B1: statistics of one reference tensor, computed by the same code (pair_stats; the B records' ref_den summed the same
# way, row sums then their sum), must agree EXACTLY: GM / LM on M; GL / LL / every DL on L; each B record's ref_den and its
# eager A/A pair's den. MEASURED in the v26 dry run: GM / LM and GL / DL equal in every case (torch's CUDA sum reduction is
# deterministic for one tensor, shape and dtype); v26's ref_den was summed in one reduction and differed from the eager A/A
# den by 0 to 3.5e-16 relative, which is why v27's probe sums it as pair_stats does. No tolerance is needed or allowed.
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


def reads_num(num) -> set:
    """v27 B2: every input the num stage reads (box/v2e_probe.py stage_num), derived from the sealed configuration: x at its
    shapes; per item that took the fast path (the probe reads nothing more for one that did not, and the extension FAILs it)
    the dispatch routes (U), the numerics cases' routes and stock M outputs, K2's (A) and M1's (U, A) routes; for the K / B
    item also B1's and K1's routes (U) and B2's M outputs."""
    xs = set(CFG["num_shapes"]) | set(CFG["dispatch_shapes"]) | set(CFG["b_shapes"]) | {T for T, _ in CFG["k1"]}
    need = {f"x_{T}" for T in xs}
    k_item = special()[0]
    for it in items():
        tag = it["tag"]
        if dig(num, "items", tag, "layer", "fast") is not True:
            continue

        def io(T, rs):
            need.update({f"ids_{tag}_{T}_{rs}", f"tw_{tag}_{T}_{rs}"})

        for T in CFG["dispatch_shapes"]:
            io(T, "U")
        for T in CFG["num_shapes"]:
            for rs in CFG["num_sets"]:
                io(T, rs)
                need.add(f"m_{tag}_{T}_{rs}")
        io(CFG["k2_T"], "A")
        need.add(f"m_{tag}_{CFG['k2_T']}_A")
        io(CFG["m1_T"], "U")
        io(CFG["m1_T"], "A")
        if tag == k_item:
            for T in CFG["b_shapes"]:
                io(T, "U")
                need.add(f"m_{tag}_{T}_U")
            for T, _ in CFG["k1"]:
                io(T, "U")
    return need


def reads_time(rec) -> set:
    """v27 B2: every input a timing block reads (box/v2e_probe.py stage_time): x at every shape; per item whose two loads
    both took the fast path, its routes of every set at every shape."""
    need = {f"x_{T}" for T in CFG["shapes"]}
    for it in items():
        tag = it["tag"]
        if all(dig(rec, "layers", tag, a, "fast") is True for a in ("L", "L2")):
            need |= {f"{k}_{tag}_{T}_{rs}" for k in ("ids", "tw") for T in CFG["shapes"] for rs in CFG["sets"]}
    return need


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


# --------------------------------------------------------------------------------------------- the extension (4.4-4.6)
def score_extension(results: Path, cfg_file) -> dict:
    book = Book(ORDER)
    stock, num, complete = stage_checks(results, cfg_file, book)
    if stock is None or num is None:
        return {"status": book.verdict("PASS"), "findings": book.f, "checked": {}}
    k_item = special()[0]
    checked = {"cases": 0, "items": 0}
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
        rf = rec.get("regroup_failed")
        if not isinstance(rf, list):
            book.add("INCOMPLETE", f"{tag}: no record of the process's regroup-check flag")
            continue
        if rf:   # the load-time check failed in this process: large calls keep the chunk loop (a FAIL, not a wrong path)
            book.add("FAIL", f"{tag}: the load-time regroup check failed in this process (runner.REGROUP_FAILED): {str(rf)[:160]}")
            continue
        n5 = rec.get("n5")
        if isinstance(n5, dict) and isinstance(n5.get("rejected"), str):
            book.add("FAIL", f"{tag} N5: the regroup statistic was rejected: {n5['rejected'][:160]}")
        elif not (isinstance(n5, dict) and is_num(n5.get("stat")) and is_num(n5.get("bound"))):
            book.add("INCOMPLETE", f"{tag} N5: no statistic ({str(n5)[:120]})")
        elif n5["bound"] != N5_BOUND or n5["stat"] < 0:
            book.add("INVALID", f"{tag} N5: bound {n5['bound']} is not the sealed 2^-4, or a negative statistic")
        elif not n5["stat"] <= N5_SHARE * n5["bound"]:
            book.add("FAIL", f"{tag} N5: regroup check statistic {n5['stat']:.4g} > half the bound {N5_SHARE * n5['bound']:.4g}")
        cases = rec.get("cases") if isinstance(rec.get("cases"), dict) else {}
        for T in CFG["num_shapes"]:
            for rs in CFG["num_sets"]:
                c = cases.get(f"{T}_{rs}")
                if case_rules(book, f"{tag} {T} {rs}", c, stock_counts(stock, tag, T, rs), T, defects=True):
                    checked["cases"] += 1
        T = CFG["k2_T"]
        k2 = rec.get("k2")
        if isinstance(k2, dict) and is_int(k2.get("plan_calls")) and k2["plan_calls"] < 2 and "patch_error" not in k2:
            book.add("FAIL", f"{tag} K2: all-local routing completed without the split (plan calls {k2['plan_calls']})")
        elif case_rules(book, f"{tag} K2 {T} A", k2, stock_counts(stock, tag, T, "A"), T, defects=False, n12=False):
            if not is_int(k2.get("plan_calls")):
                book.add("INCOMPLETE", f"{tag} K2: no plan-pass count")
            elif not d(k2["GL"]) <= N2_D * d(k2["LM"]):
                book.add("FAIL", f"{tag} K2: d(G, L) {d(k2['GL']):.4g} > {N2_D} x d(L, M) {d(k2['LM']):.4g} on all-local routing")
        m1 = rec.get("m1") if isinstance(rec.get("m1"), dict) else {}
        for rs in ("U", "A"):
            m = m1.get(rs)
            if not (isinstance(m, dict) and all(is_int(m.get(k)) and m[k] >= 0 for k in ("allocated_before", "max_allocated", "allocated_after"))
                    and m["max_allocated"] >= max(m["allocated_before"], m["allocated_after"])):
                book.add("INCOMPLETE", f"{tag} M1 {rs}: no consistent memory record")
            elif m1_bound(rs) is None:
                book.add("INCOMPLETE", f"{tag} M1 {rs}: no pre-registered bound (the analytic peak is not set)")
            elif m["max_allocated"] - m["allocated_before"] > m1_bound(rs):
                book.add("FAIL", f"{tag} M1 {rs}: peak growth {m['max_allocated'] - m['allocated_before']} B > {m1_bound(rs)} B")
    b_rules(book, num, "b1", stock_ok=False)
    b_rules(book, num, "b2", stock_ok=True)
    k1 = num.get("k1") if isinstance(num.get("k1"), dict) else {}
    for T, n in CFG["k1"]:
        r = k1.get(str(T))
        if not (isinstance(r, dict) and r.get("calls") == n and is_int(r.get("mismatch_calls")) and is_int(r.get("nonfinite_ref"))):
            book.add("INCOMPLETE", f"K1 {T}: no complete soak record ({str(r)[:120]})")
        elif r["mismatch_calls"] != 0 or r["nonfinite_ref"] != 0:
            book.add("FAIL", f"K1 {T}: {r['mismatch_calls']} of {n} queued calls differ from the first synced call "
                             f"(nonfinite in the reference: {r['nonfinite_ref']})")
    if k_item not in nitems:
        book.add("INCOMPLETE", f"the K / B item {k_item} has no record")
    if not complete:
        book.add("INCOMPLETE", "a stage record is not complete")
    return {"status": book.verdict("PASS"), "findings": book.f, "checked": checked}


def case_rules(book, where, c, counts, T, *, defects, n12=True) -> bool:
    """One numerics case: paths, raw consistency, N1-N4 (and N3's planted defects). True if it was fully evaluated."""
    if isinstance(c, dict) and isinstance(c.get("patch_error"), str):
        book.add("FAIL", f"{where}: the patched node raised on a valid input: {c['patch_error'][:160]}")
        return False
    if not isinstance(c, dict) or "error" in c:
        book.add("INCOMPLETE", f"{where}: no case record ({str(dig(c, 'error'))[:120]})")
        return False
    pairs = ("GM", "LM", "GL", "LL")
    if (not all(pair_ok(c.get(p)) and c[p]["rows"] == T for p in pairs) or c["LL"]["num"] != 0 or c["LL"]["bits_equal"] is not True or counts is None or c.get("counts") != counts
            or not (is_int(c.get("plan_calls")) and c["plan_calls"] >= 1 and isinstance(c.get("plan_rows"), list)
                    and len(c["plan_rows"]) == c["plan_calls"])):
        book.add("INCOMPLETE", f"{where}: a pair record is malformed or inconsistent, or its route counts differ from the stock stage's")
        return False
    dl = {}
    if defects:   # v27: validated before any rule, since every DL shares GL's reference L
        dd = c.get("defects") if isinstance(c.get("defects"), dict) else {}
        for k in DEFECTS:
            r = dd.get(k)
            if not (isinstance(r, dict) and is_int(r.get("applied")) and pair_ok(r.get("DL")) and r["DL"]["rows"] == T):
                book.add("INCOMPLETE", f"{where} N3 {k}: no defect record")
                return False
            if r["applied"] <= 0:
                book.add("INCOMPLETE", f"{where} N3 {k}: the defect was not planted (applied {r['applied']})")
                return False
            dl[k] = r["DL"]
    bad = (shared_ref({"GM": c["GM"], "LM": c["LM"]})
           or shared_ref({"LL": c["LL"], "GL": c["GL"], **{f"DL {k}": v for k, v in dl.items()}}))
    if bad:   # v27 B1: one reference cannot have two norms; no rule is applied to statistics that disagree
        book.add("INCOMPLETE", f"{where}: pairs sharing a reference disagree on it ({bad})")
        return False
    z = c.get("zero_G")
    if not (isinstance(z, dict) and all(is_int(z.get(k)) and z[k] >= 0 for k in ("tokens_no_local", "rows_not_plus_zero", "nonfinite"))
            and z["tokens_no_local"] == c["LM"]["b_zero_rows"] == c["GM"]["b_zero_rows"]):
        book.add("INCOMPLETE", f"{where}: the zero-route record is missing, or M's zero rows are not the tokens without a local route")
        return False
    if c.get("launch_rows_L") != chunk_rows(T):
        book.add("INVALID", f"{where}: L did not take v2d's chunk loop ({str(c.get('launch_rows_L'))[:80]})")
        return False
    if not g_path_ok(c.get("launch_rows_G"), counts, c["plan_rows"]):
        book.add("INVALID", f"{where}: G did not take the regrouped launches ({str(c.get('launch_rows_G'))[:80]})")
        return False
    gm, lm, gl = c["GM"], c["LM"], c["GL"]
    if gm["nonfinite_a"] or z["nonfinite"] or z["rows_not_plus_zero"] or gl["nonfinite_a"]:
        book.add("FAIL", f"{where} N4: nonfinite {gm['nonfinite_a']} / {z['nonfinite']}, tokens without a local route not +0: "
                         f"{z['rows_not_plus_zero']}")
    if lm["nonfinite_a"] or lm["nonfinite_b"]:
        book.add("INVALID", f"{where}: L or M has nonfinite values: the comparison base is unusable")
    if n12:
        if not d(gm) <= N1_D * d(lm):
            book.add("FAIL", f"{where} N1: d(G, M) {d(gm):.4g} > {N1_D} x d(L, M) {d(lm):.4g}")
        if not gm["rowmax"] <= N1_ROW * lm["rowmax"]:
            book.add("FAIL", f"{where} N1: rowmax(G, M) {gm['rowmax']:.4g} > {N1_ROW} x rowmax(L, M) {lm['rowmax']:.4g}")
        if not d(gl) <= N2_D * d(lm):
            book.add("FAIL", f"{where} N2: d(G, L) {d(gl):.4g} > {N2_D} x d(L, M) {d(lm):.4g}")
    for k, p in dl.items():
        if not d(p) >= N3_D * d(lm):
            book.add("FAIL", f"{where} N3 {k}: d(G_defect, L) {d(p):.4g} < {N3_D} x d(L, M) {d(lm):.4g}: not caught")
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


# --------------------------------------------------------------------------------------------- speed (4.3)
def p4_verdict(path: Path) -> dict:
    spec = importlib.util.spec_from_file_location("p4_validity", P4_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not path.exists():
        return {"verdict": "MISSING", "file": str(path)}
    return mod.verdict(path)


def median(v):
    return statistics.median(v) if v else None


def score_speed(results: Path, cfg_file) -> dict:
    book = Book(["INCOMPLETE", "INVALID"])
    stock, num, _ = stage_checks(results, cfg_file, book)   # v27 B3: speed / S3 read both records
    patched_tree = expected_trees()[1]
    pool = {}
    clocks = {}
    for name, order in BLOCKS:
        rec = stage(results, name)
        common_problems(rec, name, cfg_file, patched_tree, book)
        if rec is None:
            continue
        provenance(stock or {}, name, rec, reads_time(rec), book)
        if rec.get("order") != order:
            book.add("INVALID", f"{name}: order {rec.get('order')} is not the sealed {order}")
        p4 = p4_verdict(results / "50_v2e" / name / "clk.csv")
        clocks[name] = p4.get("verdict")
        if p4.get("verdict") != "VALID":
            book.add("INVALID", f"{name}: the P4 clock log is {p4.get('verdict')} ({p4.get('reason', '')})")
        cells = rec.get("cells") if isinstance(rec.get("cells"), dict) else {}
        layers = rec.get("layers") if isinstance(rec.get("layers"), dict) else {}
        for it in items():
            tag = it["tag"]
            lay = layers.get(tag)
            if not (isinstance(lay, dict) and all(isinstance(lay.get(a), dict) and lay[a].get("fast") is True for a in ("L", "L2"))):
                book.add("INCOMPLETE", f"{name} {tag}: its two loads are not both on the fast path")
                continue
            for rs in CFG["sets"]:
                for T in CFG["shapes"]:
                    c = cells.get(f"{tag}|{rs}|{T}")
                    counts = stock_counts(stock or {}, tag, T, rs)
                    if not isinstance(c, dict):
                        book.add("INCOMPLETE", f"{name} {tag} {rs} {T}: no cell")
                        continue
                    ms = c.get("ms") if isinstance(c.get("ms"), dict) else {}
                    if not all(isinstance(ms.get(a), list) and len(ms[a]) == CFG["reps"] and all(is_num(x) and x > 0 for x in ms[a])
                               for a in ("L", "L2", "G", "Ge")):
                        book.add("INCOMPLETE", f"{name} {tag} {rs} {T}: timing samples missing or not positive")
                        continue
                    paths = c.get("paths") if isinstance(c.get("paths"), dict) else {}
                    if counts is None or c.get("counts") != counts:
                        book.add("INVALID", f"{name} {tag} {rs} {T}: the cell's route counts are not the stock stage's")
                        continue
                    if paths.get("L") != chunk_rows(T) or paths.get("L2") != chunk_rows(T) or not g_path_ok(paths.get("G"), counts):
                        book.add("INVALID", f"{name} {tag} {rs} {T}: a wrong path (L / L2 not the chunk loop, or G not regrouped)")
                        continue
                    bc = c.get("bcg")
                    if not (isinstance(bc, dict) and is_int(bc.get("segments")) and is_int(bc.get("breaks"))
                            and bc["segments"] == 2 and bc["breaks"] == 1):
                        book.add("INVALID", f"{name} {tag} {rs} {T}: G's breakable graph is not 2 segments around 1 break")
                        continue
                    for a in ("L", "L2", "G", "Ge"):
                        pool.setdefault((T, rs, a), []).extend(ms[a])
    s, aa, ge = {}, {}, {}
    for T in CFG["shapes"]:
        for rs in CFG["sets"]:
            L, G, L2, Ge = (median(pool.get((T, rs, a), [])) for a in ("L", "G", "L2", "Ge"))
            if L and G:
                s[f"{T}_{rs}"] = L / G
            if L and L2:
                aa[f"{T}_{rs}"] = L / L2
            if G and Ge:
                ge[f"{T}_{rs}"] = Ge / G
            if T in big_t() and L and L2 and abs(L / L2 - 1) > AA_BAND:
                book.add("INVALID", f"A/A {T} {rs}: median L / median L2 = {L / L2:.4f}, outside +-{AA_BAND:.0%}")
    need = [f"{T}_{rs}" for T in CFG["shapes"] for rs in CFG["sets"]]
    if any(k not in s for k in need):
        book.add("INCOMPLETE", f"no ratio for {[k for k in need if k not in s][:4]}")
    s3 = dispatch_rule(num, stock)
    if s3 is None:
        book.add("INCOMPLETE", "S3: the dispatch record is missing or malformed")
    pre = book.verdict(None)
    s1 = s2 = stop = None
    if pre is None:
        s1 = s["16384_U"] >= S1_U and s["16384_S"] >= S1_S
        s2 = all(s[f"{T}_{rs}"] >= S2_MIN for T in big_t() for rs in CFG["sets"])
        stop = s["16384_U"] < STOP_U or s["16384_S"] < STOP_S or not s2
        verdict = "STOP" if stop else ("GO" if s1 and s2 and s3 else "BETWEEN")
    else:
        verdict = pre
    m = {}
    for it in items():
        tm = dig(stock, "items", it["tag"], "timing")
        for k, v in (tm.items() if isinstance(tm, dict) else ()):
            if isinstance(v, dict) and isinstance(v.get("ms"), list):
                m.setdefault(k, []).extend(x for x in v["ms"] if is_num(x))
    cross = {}
    for rs in CFG["sets"]:
        ok = [T for T in CFG["shapes"] if s.get(f"{T}_{rs}") is not None]
        cross[rs] = next((T for i, T in enumerate(ok) if all(s[f"{T2}_{rs}"] >= 1.0 for T2 in ok[i:])), None)
    return {"status": verdict, "findings": book.f, "s": s, "aa": aa, "eager_over_replay": ge, "S1": s1, "S2": s2, "S3": s3,
            "S_STOP": stop, "clocks": clocks, "M_median_ms": {k: median(v) for k, v in m.items()}, "crossover": cross,
            "medians_ms": {f"{T}_{rs}_{a}": median(pool.get((T, rs, a), [])) for T in CFG["shapes"] for rs in CFG["sets"]
                           for a in ("L", "L2", "G", "Ge")}}


def dispatch_rule(num, stock):
    """S3 (both directions): below 8,192 tokens the module's own forward takes v2d's chunk loop and no node; from 8,192 up
    it takes the node and its regrouped launches."""
    if num is None:
        return None
    ok = True
    for it in items():
        if dig(num, "items", it["tag"], "layer", "fast") is not True:   # v28: E-D's precondition (reads_num's own)
            return None
        disp = dig(num, "items", it["tag"], "dispatch")
        if not isinstance(disp, dict):
            return None
        for T in CFG["dispatch_shapes"]:
            r = disp.get(str(T))
            counts = stock_counts(stock or {}, it["tag"], T, "U")
            if not (isinstance(r, dict) and isinstance(r.get("takes_node"), bool) and isinstance(r.get("launch_rows"), list)
                    and r.get("counts") == counts and counts is not None):
                return None
            if T in small_t():
                ok = ok and r["takes_node"] is False and r["launch_rows"] == chunk_rows(T)
            elif T >= T_BIG:
                ok = ok and r["takes_node"] is True and g_path_ok(r["launch_rows"], counts)
    return ok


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
    out = ["# v28 stage 3 extension (box/v2e_score.py)", "", f"**EXTENSION (stage 3): {e['status']}**  (cases evaluated: "
           f"{e['checked'].get('cases')}, items: {e['checked'].get('items')})", "", f"**SPEED: {s['status']}**  S1 {s['S1']}, "
           f"S2 {s['S2']}, S3 {s['S3']}, S-STOP {s['S_STOP']}; clocks {s['clocks']}", ""]
    for name, book in (("extension", e["findings"]), ("speed", s["findings"])):
        for k, v in book.items():
            out += [f"- {name} {k}: {x}" for x in v[:40]]
    out += ["", "| T | set | s = L/G | A/A L/L2 | Ge/G | L ms | G ms | M ms |", "|---|---|---|---|---|---|---|---|"]
    for T in CFG["shapes"]:
        for rs in CFG["sets"]:
            k = f"{T}_{rs}"
            f = lambda v: "" if v is None else f"{v:.4f}"  # noqa: E731
            out.append(f"| {T} | {rs} | {f(s['s'].get(k))} | {f(s['aa'].get(k))} | {f(s['eager_over_replay'].get(k))} | "
                       f"{f(s['medians_ms'].get(k + '_L'))} | {f(s['medians_ms'].get(k + '_G'))} | {f(s['M_median_ms'].get(k))} |")
    out += ["", f"Crossover (smallest shape from which G is never slower than L), per set: {s['crossover']} (the rule's threshold: 8192)"]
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
