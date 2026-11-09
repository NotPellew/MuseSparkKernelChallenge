#!/usr/bin/env python3
"""Mutation test of both scorers (v7, Yannic 2026-11-08, decision B). Standard library only, CPU, no network.

From the PASSING fixture of each scorer (tests/fixtures_scorer.py S0, tests/fixtures_stage2b.py P0: producer-complete
records), every record the verdict reads is mutated, one mutation at a time, and the FULL scorer (m0e_score.final /
stage2b_score.final, the functions the CLI runs) scores the result. Requirement: no mutation still scores PASS, except an
explicit, justified whitelist (WHITELIST below), reported with its counts.

  JSON records: for every leaf and container field: delete, null, true, false, "", [], {}, 0, -1, NaN, inf, a wrong-type
    string ("x"; for a str field: the value + "_x"), and an extra element (a list: a copy of its last element appended;
    an object: an extra key) plus, for every object, a duplicate key (raw JSON). In a list of more than three entries of one
    scalars, element mutations are applied to its first, middle and last entry (every list itself is mutated as a
    container; every element of a list of objects or lists is mutated).
    A mutation that leaves the value identical (same JSON type and value) is a no-op and is not counted.
  Text records the verdict reads (md5 listings, exit codes, hashes, logs, client outputs, the NVML CSV): deleted, emptied, a
    garbage line appended, the last line duplicated, the last line dropped.
v13 (the one-build patch 1f448599): no Part A, no frozen artifact and no Part B bounds, so no replay step; the stage 3
records are the warm-up's, Part B's, the fetch state, the cleanup receipt and the run identity.
v14 REPORT ONLY (Yannic, 2026-11-09): the passing stage 3 fixture also carries every item's `decode_rows` and a passing
40_companion/ directory. Their mutations survive as PASS by design (one whitelist rule each, below), and a stronger check
shows they are verdict-free: every such mutation must leave the verdict PASS and summary.json byte-identical to the
unmutated run's. The one exception is the raw duplicate key inside decode_rows, which breaks the item FILE's strict JSON
(decision B) and must score INCOMPLETE, as any duplicate key does.

  python3 -I -B serving/m0e_20261109_v14/tests/mutation_scorers.py [--jobs N] [--out FILE.json]
  M0E_SCORER_PACKET=<packet dir> runs the same mutations against another packet's scorers (fail-first on v6)."""
import argparse
import copy
import fnmatch
import importlib.util
import json
import math
import multiprocessing
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


F3 = load_module("fx3", HERE / "fixtures_scorer.py")     # honours M0E_SCORER_PACKET
F2 = load_module("fx2", HERE / "fixtures_stage2b.py")
S3, S2 = F3.S, F2.S
NAN, INF = float("nan"), float("inf")
MUTS = ("delete", "null", "true", "false", "empty_str", "empty_list", "empty_obj", "zero", "minus_one", "nan", "inf",
        "wrong_str", "extra", "dup_key")
TEXT_MUTS = ("t_delete", "t_empty", "t_garbage", "t_dup_last", "t_drop_last")

# ------------------------------------------------------------------------------------------------ the whitelist
# A surviving PASS is allowed ONLY if one rule below matches it: (scorer, record glob, field glob, mutations, reason[, test
# on the original value]). Globs match the NORMALIZED names: every list index is '#', an item tag is TAG, an arm ARM
# (stage2b arms are listed where it matters); '|' separates alternatives. Every rule names why the mutated value is still
# in its producer's domain AND satisfies the rule text, or why the field is never a verdict input.
VALUE_MUTS = "null|true|false|empty_str|empty_list|empty_obj|zero|minus_one|nan|inf|wrong_str|extra|dup_key"
# a mapped file outside every sglang package, by the producer's own selection (stage2b_arm.py PKG_RE; the fixture's roots
# both end in /python/sglang)
NON_PACKAGE = lambda orig: re.search(r"/(?:python|site-packages|dist-packages)/sglang/", str(orig)) is None   # noqa: E731
WHITELIST = [
    ("s3", "*/stage_*.json", "server.enable_two_batch_overlap|server.enable_single_batch_overlap|server.enable_pdmux", VALUE_MUTS,
     "diagnostic only: rp.publish_judge()'s copy of SGLang's overlap flags (realprobe.py:166-167); no verdict reads them, "
     "and their type comes from SGLang's runtime context, not verified on this image, so it is not constrained"),
    ("s3", "*/stage_*.json", "server.published|server.moe_runner_backend", "wrong_str",
     "diagnostic only: free text of the server report (no verdict reads it); a nonempty str is its domain"),
    ("s3", "*", "*admission.log", "extra", "diagnostic only: admission's last <= 4 log lines, free text beside its outcome"),
    ("s3", "01_warm/run/stage_warm.json", "throwaway.bounds_used", "wrong_str",
     "diagnostic only: the warm-up's free-text note (its bounds are checked before and after, sealed values)"),
    ("s3", "*", "*hook.update_refusal", "wrong_str", "in-domain: the refusal message plus '_x' still holds the patch's "
     "refusal text, which is exactly the hook rule (v2 PREREG section 3)"),
    ("s3", "*", "*memory.max_allocated|*memory.max_reserved|*memory.allocated_end", "zero",
     "in-domain, diagnostic only: a torch byte count (an int >= 0); the rule requires the record, not a value"),
    ("s3", "*", "*phases.inverse_s|*phases.reference_s", "extra",
     "diagnostic only: one timed call more (the count depends on admission's path; PREREG section 9: phase times are "
     "diagnostics); the list keeps its minimum"),
    ("s3", "*", "*phases.inverse_s#|*phases.reference_s#", "delete",
     "diagnostic only: one timed call fewer, above the list's minimum (an admitted item: 1 each)"),
    ("s3", "*/items/TAG.json", "defects#.group_start|defects#.scale_change.channel", "zero",
     "in-domain, diagnostic only: the planted defect's channel (the argmax of the norm gain, data-dependent); channel 0 "
     "and k-group 0 are valid positions; the dose and the statistics are the rules"),
    ("s3", "fetch/fetch_state.json", "bytes_used|client.resolves|client.gets|client.resets|client.http_errors", "zero",
     "diagnostic only: the fetcher's byte and request counters (status and the per-item completion are the rule)"),
    ("s3", "fetch/fetch_state.json", "items_failed", "extra",
     "diagnostic only: a retried item id; 'complete' already requires every planned item done (hfrange.py:566)"),
    ("s3", "nvml_memory.csv", "", "t_garbage|t_dup_last|t_drop_last",
     "report only: the rule needs one NVML sample row; extra, repeated or one fewer rows are report data"),
    ("s2", "02b_tiny/ARM/arm.json", "before.gpu_used_mib|after.gpu_used_mib", "zero",
     "in-domain and rule-satisfying: 0 MiB is an int >= 0 and at most 1,024 MiB (an idle GPU)"),
    ("s2", "02b_tiny/handoff.json", "gpu_used_mib", "zero", "in-domain and rule-satisfying: 0 MiB is at most 1,024 MiB"),
    ("s2", "02b_tiny/ARM/arm.json", "proof.processes#", "delete",
     "no rule fixes the session's other processes: the rules bind every RECORDED process, the session leader (the "
     "launcher, required), exactly one scheduler and the aggregate; a missing resource-tracker or detokenizer record "
     "removes no package evidence (the detokenizer maps no package file, PREREG section 2)",
     lambda orig: "sglang.launch_server" not in str(orig) and "sglang::scheduler" not in str(orig)),
    ("s2", "02b_tiny/ARM/arm.json", "proof.processes#.cmdline", "wrong_str",
     "in-domain: a readable command line + '_x'; its role (python process, renamed worker, scheduler) is unchanged"),
    ("s2", "02b_tiny/ARM/arm.json", "proof.processes#.mapped#", "delete|wrong_str",
     "in-domain: a mapped file outside every sglang package; rule (e) compares only the package files",
     NON_PACKAGE),
    ("s2", "02b_tiny/ARM/arm.json", "stop.killed", "true", "diagnostic: whether the stop needed KILL; the rule is that "
     "nothing of the session is left (stop.left == []), the port closed and the GPU free"),
    ("s2", "02b_tiny/ARM/arm.json", "stop.server_rc", "minus_one|null",
     "diagnostic: the server's exit status after TERM/KILL (an int, or null if it had not been reaped); the rule is the stop"),
    ("s2", "02b_tiny/ARM/client_*.out", "", "t_garbage",
     "free text: the rules read the turn lines and the one summary line; another line is not a turn"),
    ("s2", "02b_tiny/ARM/ids_*.json", "*#", "zero", "in-domain: token id 0 is in [0, 8192)"),
    ("s2", "02b_tiny/ARM/server.log", "", "t_drop_last|t_dup_last|t_garbage",
     "free text: the rules read only the [fast-moe] lines (the last line is the 'fired up' line)"),
    ("s2", "02b_tiny/stock_*/server.log", "", "t_empty",
     "a stock log's rule is the absence of [fast-moe] lines (an empty stock log satisfies it); the patched log's lines "
     "are required"),
    ("s2", "02b_tiny/handoff.json", "clean", "false", "the handoff producer's own conclusion, never trusted: the scorer "
     "recomputes every condition from the facts"),
    ("s2", "02b_tiny/handoff.json", "problems", "extra", "the handoff producer's own conclusions, never trusted"),
    ("s2", "02b_tiny/handoff.json", "dev_shm|dev_shm_new", "null|extra", "report only (PREREG section 3: /dev/shm entries "
     "hold host memory, which the MemAvailable condition bounds)"),
    ("s2", "02b_tiny/overlay.json", "patch", "wrong_str",
     "diagnostic: the overlay's patch path; the patch md5 is the rule"),
    ("s2", "02b_tiny/verify_tiny.log", "", "t_dup_last|t_garbage", "free text: the rule is the 'verify_tiny: PASS' line"),
    # v14 REPORT ONLY (Yannic, 2026-11-09): never a verdict input; main() also requires an unchanged summary.json for these
    ("s3", "*/items/TAG.json", "decode_rows*", "delete|" + VALUE_MUTS,
     "report only (v14, Yannic 2026-11-09): m0e_score.py removes `decode_rows` from the item record before any check; "
     "verdict-free is checked separately (verdict PASS and summary.json unchanged)"),
    ("s3", "40_companion/*", "*", "delete|" + VALUE_MUTS + "|" + "|".join(TEXT_MUTS),
     "report only (v14, Yannic 2026-11-09): the companion GPU test runs after both verdicts; no scorer reads 40_companion/; "
     "verdict-free is checked separately (verdict PASS and summary.json unchanged)"),
]


def report_only(rec: str, field: str) -> bool:
    """v14: a report-only record or field (the decode rows of an item record, anything in 40_companion/)."""
    return rec.startswith("40_companion/") or (rec.startswith("20_part_b/run/items/") and field.startswith("decode_rows"))


def norm(scorer, rec, field):
    rec = re.sub(r"L\d+\.r\d+\.json$", "TAG.json", rec)
    rec = re.sub(r"^02b_tiny/(stock_a|stock_b|patched)/", r"02b_tiny/ARM/", rec) if scorer == "s2" else rec
    return rec, re.sub(r"\[\d+\]", "#", field)


def allowed(scorer, rec, field, mut, orig=None):
    """The reason of the first whitelist rule matching this surviving PASS, else None. Stage 2b record globs are tried on
    the arm-specific name too (02b_tiny/stock_*/server.log)."""
    nrec, nfield = norm(scorer, rec, field)
    for rule in WHITELIST:
        sc, rg, fg, mg, why = rule[:5]
        test = rule[5] if len(rule) > 5 else None
        if sc != scorer:
            continue
        if not any(fnmatch.fnmatchcase(nrec, r) or fnmatch.fnmatchcase(rec, r) for r in rg.split("|")):
            continue
        if not any(fnmatch.fnmatchcase(nfield, f) for f in fg.split("|")):
            continue
        if mut not in mg.split("|"):
            continue
        if test is not None and not test(orig):
            continue
        return why
    return None


# ------------------------------------------------------------------------------------------------ fixtures
def base_s3(d: Path):
    w, a, b = F3.warm_record(), F3.part_a_items(), F3.part_b_items()
    F3.write(d, w, a, b)
    if hasattr(F3, "companion_dir"):   # v14 REPORT ONLY: a passing companion run's directory
        F3.companion_dir(d, "pass")


def base_s2(d: Path):
    dd, w = F2.build(d)
    F2.write(dd, w)


def score(scorer, d: Path):
    """The full scorer on d: ('PASS' | verdict | 'CRASH: ...'); its own stdout line is discarded."""
    import contextlib
    import io
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return _score(scorer, d)
    except Exception as exc:  # noqa: BLE001  (a crash is no PASS; counted apart)
        return f"CRASH {type(exc).__name__}: {str(exc)[:80]}"


def _score(scorer, d: Path):
    if scorer == "s3":
        code = S3.final(d)
        v = json.loads((d / "summary.json").read_text())["verdict"]
        return v if S3.CODES.get(v) == code else f"INCONSISTENT {v}/{code}"
    code = S2.final(d)
    v = json.loads((d / "02b_tiny/score.json").read_text())["verdict"]
    return "PASS" if (v == "STAGE 2 PASS" and code == 0) else v


def json_records(scorer, d: Path) -> list:
    if scorer == "s3":
        pats = ["fetch/fetch_state.json", "cleanup_receipt.json", "01_warm/run/stage_warm.json", "20_part_b/run/stage_part_b.json",
                "20_part_b/run/items/*.json", "40_companion/*.json"]   # v13: no 10_part_a records; v14: the companion's record
    else:
        pats = ["02b_tiny/overlay.json", "02b_tiny/handoff.json", "02b_tiny/*/arm.json", "02b_tiny/*/ids_c1.json",
                "02b_tiny/*/ids_c4.json"]
    return sorted(str(p.relative_to(d)) for pat in pats for p in d.glob(pat))


def text_records(scorer, d: Path) -> list:
    if scorer == "s3":
        pats = ["01_warm/exitcode", "20_part_b/exitcode", "patch_md5.txt", "cuda_sha256.txt", "nvml_memory.csv",   # v13
                "40_companion/*.rc", "40_companion/*.xml", "40_companion/*.log", "40_companion/*.txt", "40_companion/*.seconds",
                "40_companion/*.cap"]   # v14: the companion's receipts (report only)
    else:
        pats = ["02b_tiny/tools_md5.txt", "02b_tiny/tiny_md5_before.txt", "02b_tiny/tiny_md5_after.txt", "02b_tiny/*.rc",
                "02b_tiny/image_pkg.txt", "02b_tiny/verify_tiny.log", "02b_tiny/*/client_*.out", "02b_tiny/*/server.log"]
    return sorted(str(p.relative_to(d)) for pat in pats for p in d.glob(pat))


def paths(v, keys=()):
    """Every field (containers and leaves) as a key tuple; long lists of scalars sampled at their first, middle and last
    entry; every element of a list of containers."""
    out = [keys]
    if isinstance(v, dict):
        for k in v:
            out += paths(v[k], keys + (k,))
    elif isinstance(v, list):
        scalars = all(not isinstance(x, (dict, list)) for x in v)   # records of different kinds: every one is mutated
        idx = sorted({0, len(v) // 2, len(v) - 1}) if scalars and len(v) > 3 else range(len(v))
        for i in idx:
            out += paths(v[i], keys + (i,))
    return out


def show(keys) -> str:
    """The display form of a key tuple: '.key' and '[i]' ('a.b[2].c'); used by the whitelist globs and the report."""
    s = ""
    for k in keys:
        s += f"[{k}]" if isinstance(k, int) else (f".{k}" if s else str(k))
    return s


def get_parent(rec, keys):
    cur = rec
    for k in keys[:-1]:
        cur = cur[k]
    return cur, keys[-1]


def same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def mutate(rec, path, mut):
    """(new JSON text) or None for a no-op / inapplicable mutation."""
    r = copy.deepcopy(rec)
    if path == ():
        cur = r
        parent = key = None
    else:
        parent, key = get_parent(r, path)
        cur = parent[key]
    if mut == "dup_key":
        if not isinstance(cur, dict) or not cur:
            return None
        k0 = next(iter(cur))
        decoy = json.dumps(k0) + ": " + json.dumps(cur[k0]) + ", "
        marker = {"__m__": "__MARK__"}
        if parent is None:
            return "{" + decoy + json.dumps(cur)[1:]
        parent[key] = marker
        text = json.dumps(r)
        return text.replace(json.dumps(marker), "{" + decoy + json.dumps(cur)[1:], 1)
    if mut == "delete":
        if parent is None:
            return ""
        del parent[key]
        return json.dumps(r)
    if mut == "extra":
        if isinstance(cur, list):
            new = cur + [copy.deepcopy(cur[-1]) if cur else "x"]
        elif isinstance(cur, dict):
            new = {**cur, "__extra__": 1}
        else:
            return None
    else:
        new = {"null": None, "true": True, "false": False, "empty_str": "", "empty_list": [], "empty_obj": {}, "zero": 0,
               "minus_one": -1, "nan": NAN, "inf": INF,
               "wrong_str": (cur + "_x") if isinstance(cur, str) else "x"}[mut]
    if same(new, cur):
        return None
    if parent is None:
        return json.dumps(new)
    parent[key] = new
    return json.dumps(r)


def text_mutate(text, mut):
    lines = text.splitlines(keepends=True)
    if mut == "t_delete":
        return None
    if mut == "t_empty":
        return "" if text else False
    if mut == "t_garbage":
        return text + ("" if text.endswith("\n") or not text else "\n") + "garbage line not written by the producer\n"
    if mut == "t_dup_last":
        return text + (lines[-1] if lines else "") if lines else False
    if mut == "t_drop_last":
        return "".join(lines[:-1]) if lines else False
    raise ValueError(mut)


def worker(args):
    """Each worker builds the passing fixture once at its own fixed path w (stage 2b records name absolute paths, e.g. the
    client's --save-ids) and restores w from a pristine copy before every mutation."""
    scorer, _, tasks = args
    rows = []
    with tempfile.TemporaryDirectory() as td:
        d, pristine = Path(td) / "w", Path(td) / "pristine"
        d.mkdir()
        (base_s3 if scorer == "s3" else base_s2)(d)
        shutil.copytree(d, pristine)
        score(scorer, d)
        base_summary = (d / "summary.json").read_text() if (d / "summary.json").exists() else None
        for rec_rel, field, mut in tasks:
            shutil.rmtree(d)
            shutil.copytree(pristine, d)
            orig = None
            p = d / rec_rel
            if mut.startswith("t_"):
                new = text_mutate(p.read_text(), mut)
                if new is False:
                    continue
                if new is None:
                    p.unlink()
                else:
                    p.write_text(new)
            else:
                rec0 = json.loads(p.read_text())
                if field:
                    par, k = get_parent(rec0, field)
                    orig = par[k]
                new = mutate(rec0, field, mut)
                if new is None:
                    continue
                p.write_text(new)
            v = score(scorer, d)
            same = scorer == "s3" and (d / "summary.json").exists() and (d / "summary.json").read_text() == base_summary
            rows.append((scorer, rec_rel, show(field), mut, v, repr(orig)[:200], same))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out")
    a = ap.parse_args()
    packet = os.environ.get("M0E_SCORER_PACKET") or str(HERE.parent)
    print(f"scorers under test: {packet}/box/m0e_score.py, {packet}/box/stage2b_score.py", flush=True)
    summary, survivors, allowed_rows, crashes, ro_changed = {}, [], [], [], []
    with tempfile.TemporaryDirectory() as td:
        for scorer, build in (("s3", base_s3), ("s2", base_s2)):
            base = Path(td) / scorer
            base.mkdir()
            build(base)
            v = score(scorer, base)
            print(f"{scorer}: the passing fixture scores {v}", flush=True)
            if v != "PASS":
                print(f"MUTATION_TEST_BASE_NOT_PASS {scorer} {v}")
                return 1
            tasks = []
            for rel in json_records(scorer, base):
                rec = json.loads((base / rel).read_text())
                for f in paths(rec):
                    tasks += [(rel, f, m) for m in MUTS]   # f: a key tuple (shown as show(f))
            for rel in text_records(scorer, base):
                tasks += [(rel, (), m) for m in TEXT_MUTS]
            chunks = [tasks[i::a.jobs] for i in range(a.jobs)]
            with multiprocessing.get_context("fork").Pool(a.jobs) as pool:
                rows = [r for part in pool.map(worker, [(scorer, str(base), c) for c in chunks]) for r in part]
            n = len(rows)
            passed = [r for r in rows if r[4] == "PASS"]
            wl = [(r, allowed(*r[:4], orig=r[5])) for r in passed]
            bad = [r for r, why in wl if not why]
            crashes += [r for r in rows if r[4].startswith("CRASH")]
            survivors += bad
            allowed_rows += [(r, why) for r, why in wl if why]
            ro = [r for r in rows if report_only(r[1], r[2])]
            parse = [r for r in ro if r[3] == "dup_key" and r[1].startswith("20_part_b/run/items/")]
            ro_bad = [r for r in ro if not ((r[4] == "PASS" and r[6]) or (r in parse and r[4] == "INCOMPLETE"))]
            ro_changed += ro_bad
            summary_ro = {"mutations": len(ro), "verdict_PASS_and_summary_unchanged": len(ro) - len(parse) - len(ro_bad),
                          "duplicate_key_in_decode_rows_INCOMPLETE": len(parse) - len([r for r in ro_bad if r in parse]),
                          "changed_NOT_ALLOWED": len(ro_bad)}
            summary[scorer] = {"records": len(json_records(scorer, base)) + len(text_records(scorer, base)),
                               "json_records": len(json_records(scorer, base)), "text_records": len(text_records(scorer, base)),
                               "mutations_run": n, "not_pass": n - len(passed), "pass_whitelisted": len(passed) - len(bad),
                               "pass_NOT_whitelisted": len(bad),
                               "crashes": len([r for r in rows if r[4].startswith("CRASH")]), "report_only": summary_ro}
            print(f"{scorer}: {json.dumps(summary[scorer])}", flush=True)
    for r in survivors[:400]:
        print(f"SURVIVOR {r[0]} {r[1]} {r[2] or '<root>'} {r[3]}", flush=True)
    rules = {}
    for r, why in allowed_rows:
        rules.setdefault(why, []).append(f"{r[0]} {r[1]} {r[2]} {r[3]}")
    for r in ro_changed[:200]:
        print(f"REPORT_ONLY_CHANGED {r[0]} {r[1]} {r[2] or '<root>'} {r[3]} -> {r[4]} (summary unchanged {r[6]})", flush=True)
    out = {"packet": packet, "summary": summary, "survivors_not_whitelisted": [list(r) for r in survivors],
           "report_only_changed": [list(r) for r in ro_changed],
           "whitelisted": {why: {"count": len(v), "examples": v[:6]} for why, v in rules.items()},
           "crashes": [list(r) for r in crashes[:200]]}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    total_bad = sum(s["pass_NOT_whitelisted"] for s in summary.values()) + len(ro_changed)
    print(f"MUTATION_TEST {'OK' if total_bad == 0 else 'FAIL'}: " + "; ".join(
        f"{k}: {s['mutations_run']} mutations, {s['not_pass']} not PASS, {s['pass_whitelisted']} PASS whitelisted, "
        f"{s['pass_NOT_whitelisted']} PASS not whitelisted, {s['crashes']} crashes; report-only {s['report_only']['mutations']} "
        f"mutations, {s['report_only']['changed_NOT_ALLOWED']} changed a verdict or summary.json" for k, s in summary.items()))
    return 0 if total_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
