#!/usr/bin/env python3
"""Mechanical, fail-closed scorer for the M0e box plan (PREREG_m0e.md section 5). Standard library only.

  python3 -I m0e_score.py part-a --results DIR   derive and freeze the small-build bounds -> 10_part_a/small_bounds.json
  python3 -I m0e_score.py final --results DIR    the verdict -> SUMMARY.md, summary.json

Exit codes: 0 PASS (smoke), 1 FAIL, 3 INCOMPLETE, 4 FETCH FAILED CLOSED, 5 NOT SEPARABLE (small build), 7 INVALID.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAN = HERE.parent / "manifest"
R = 4.0
MAIN_BOUNDS = (0.130, 2.70e-3)
MIXED_BOUND = 2.0**-4
REQUIRED = {"Q-expert": "bias", "K-expert": "bias", "K-expert-neg": "bias", "K-scale16": "excess", "O-group16": "excess"}
MUTANTS = ("drop_second_route", "weight_pairing", "expert_swap")
CODES = {"PASS": 0, "FAIL": 1, "INCOMPLETE": 3, "FETCH FAILED CLOSED": 4, "NOT SEPARABLE": 5, "INVALID": 7}
ORDER = ("FETCH FAILED CLOSED", "INCOMPLETE", "INVALID", "NOT SEPARABLE", "FAIL", "PASS")


def finite(*v) -> bool:
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)


def dose_ok(d: dict) -> bool:
    dose = d.get("dose") or {}
    if d["defect"] == "Q-expert":
        return finite(dose.get("steps")) and 0.8 * 0.465 <= dose["steps"] <= 1.25 * 0.465
    if d["defect"] == "K-scale16" and d.get("same_build") is not True:
        return False
    return finite(dose.get("rel")) and dose["rel"] > 0


def load_part(results: Path, stage: str, part: str, problems: list):
    """(planned tags, {tag: record}) for one part; every incompleteness is appended to `problems`."""
    planned = [it["tag"] for it in json.loads((MAN / "items.json").read_text())["items"] if it["part"] == part]
    d = results / ("10_part_a" if part == "A" else "20_part_b")
    if (d / "skipped").exists() or not (d / "run" / f"stage_{stage}.json").exists():
        problems.append(f"part {part}: no stage record (skipped, killed or not run)")
        return planned, {}
    st = json.loads((d / "run" / f"stage_{stage}.json").read_text())
    if st.get("verdict") != "DONE":
        problems.append(f"part {part}: stage verdict {st.get('verdict')} ({str(st.get('error'))[:160]})")
    rc = (d / "exitcode").read_text().strip() if (d / "exitcode").exists() else "missing"
    if rc != "0":
        problems.append(f"part {part}: stage exit code {rc}")
    done = st.get("items_done", [])
    if len(done) != len(set(done)):
        problems.append(f"part {part}: duplicate items {sorted({t for t in done if done.count(t) > 1})}")
    for f in st.get("items_failed", []):
        problems.append(f"part {part}: {f.get('item')} failed: {f.get('why')}")
    recs = {}
    for tag in planned:
        p = d / "run" / "items" / f"{tag}.json"
        if tag not in done or not p.exists():
            problems.append(f"part {part}: {tag} missing")
            continue
        rec = json.loads(p.read_text())
        if rec.get("item") != tag:
            problems.append(f"part {part}: {p.name} holds item {rec.get('item')}")
            continue
        recs[tag] = rec
    extra = sorted(set(p.stem for p in (d / "run" / "items").glob("*.json")) - set(planned)) if (d / "run" / "items").exists() else []
    if extra:
        problems.append(f"part {part}: unplanned items {extra}")
    return planned, recs


def check_defects(recs: dict, builds: tuple, invalid: list, problems: list) -> list:
    rows = []
    for tag, rec in recs.items():
        got = {(d.get("defect"), d.get("build")): d for d in rec.get("defects", [])}
        for name, stat in REQUIRED.items():
            for b in builds:
                d = got.get((name, b))
                if d is None:
                    problems.append(f"{tag}: required defect {name} on the {b} build missing")
                    continue
                if not dose_ok(d):
                    invalid.append(f"{tag}: {name} ({b}) dose invalid: {d.get('dose')} same_build={d.get('same_build')}")
                if not finite(d.get(stat)):
                    invalid.append(f"{tag}: {name} ({b}) statistic {stat} is not finite")
                rows.append({"item": tag, "defect": name, "build": b, "stat": stat, "value": d.get(stat)})
    return rows


def part_a(results: Path, write: bool = True) -> tuple:
    problems, invalid = [], []
    planned, recs = load_part(results, "part_a", "A", problems)
    noise = {"bias": 0.0, "excess": 0.0}
    for tag, rec in recs.items():
        if not (rec.get("path") or {}).get("ok"):
            invalid.append(f"{tag}: path check failed: {rec.get('path')}")
        blocks = (rec.get("clean") or {}).get("small") or {}
        bias, excess = blocks.get("bias", []), blocks.get("excess", [])
        if len(bias) != 32 or len(excess) != 32:
            problems.append(f"{tag}: small-build clean blocks {len(bias)}/{len(excess)} of 32")
            continue
        if not finite(*bias, *excess):
            invalid.append(f"{tag}: nonfinite clean small-build statistic")
            continue
        noise["bias"] = max(noise["bias"], max(abs(v) for v in bias))
        noise["excess"] = max(noise["excess"], max(excess))
    rows = check_defects(recs, ("small",), invalid, problems)
    art = {"rule": "bound = sqrt(N x D); separable iff D / N >= 4 for both statistics", "items": sorted(recs), "R": R}
    separable = not problems and not invalid
    for stat in ("bias", "excess"):
        vals = [abs(r["value"]) for r in rows if r["stat"] == stat and finite(r["value"])]
        D = min(vals) if vals else 0.0
        N = noise[stat]
        ratio = D / N if N > 0 else (math.inf if D > 0 else 0.0)
        ok = D > 0 and ratio >= R
        art[stat] = {"N": N, "D": D, "ratio": ratio if math.isfinite(ratio) else "inf", "separates": ok,
                     "bound": math.sqrt(N * D) if N > 0 else D / R}
        separable = separable and ok
    art["separable"] = separable
    art["problems"], art["invalid"] = problems, invalid
    code = 3 if problems else 7 if invalid else 0 if separable else 5
    if write:
        d = results / "10_part_a"
        d.mkdir(parents=True, exist_ok=True)
        body = json.dumps(art, indent=1, sort_keys=True) + "\n"
        (d / "small_bounds.json").write_text(body)
        (d / "small_bounds.sha256").write_text(hashlib.sha256(body.encode()).hexdigest() + "\n")
    return code, art


def final(results: Path) -> int:
    verdicts, notes = [], []
    fs = results / "fetch" / "fetch_state.json"
    if (results / "fetch" / "FETCH_ABORT.json").exists() or (fs.exists() and json.loads(fs.read_text()).get("status") == "aborted"):
        verdicts.append(("FETCH FAILED CLOSED", "the fetcher refused or aborted"))
    rec = json.loads((results / "cleanup_receipt.json").read_text()) if (results / "cleanup_receipt.json").exists() else {}
    if rec.get("verified") is not True:
        verdicts.append(("INCOMPLETE", f"cleanup not verified: {rec or 'no receipt'}"))
    code_a, art = part_a(results, write=False)
    sealed = results / "10_part_a" / "small_bounds.json"
    if sealed.exists():
        frozen = json.loads(sealed.read_text())
        sha = hashlib.sha256(sealed.read_bytes()).hexdigest()
        want = (results / "10_part_a" / "small_bounds.sha256").read_text().strip() if (results / "10_part_a" / "small_bounds.sha256").exists() else None
        if sha != want or json.dumps(frozen, sort_keys=True) != json.dumps(json.loads(json.dumps(art, sort_keys=True)), sort_keys=True):
            verdicts.append(("INVALID", "the frozen Part A artifact does not match its hash or its recomputation"))
    else:
        verdicts.append(("INCOMPLETE", "no frozen Part A artifact"))
    if code_a == 3:
        verdicts += [("INCOMPLETE", p) for p in art["problems"]]
    if code_a == 7:
        verdicts += [("INVALID", p) for p in art["invalid"]]
    part_b_ran = (results / "20_part_b" / "run").exists()
    if code_a == 5:
        verdicts.append(("NOT SEPARABLE", f"small build: bias {art['bias']}, excess {art['excess']}"))
        if part_b_ran:
            verdicts.append(("INVALID", "Part B ran although Part A did not separate"))
    elif code_a == 0:
        verdicts += score_part_b(results, art, notes)
    verdict = next(v for v in ORDER if v in {x for x, _ in verdicts} | {"PASS"})
    write_summary(results, verdict, verdicts, notes, art)
    return CODES[verdict]


def score_part_b(results: Path, art: dict, notes: list) -> list:
    problems, invalid, out = [], [], []
    planned, recs = load_part(results, "part_b", "B", problems)
    small = (art["bias"]["bound"], art["excess"]["bound"])
    st = json.loads((results / "20_part_b/run/stage_part_b.json").read_text()) if (results / "20_part_b/run/stage_part_b.json").exists() else {}
    if st and st.get("small_bounds") != list(small):
        invalid.append(f"Part B ran with bounds {st.get('small_bounds')}, the artifact says {list(small)}")
    fallbacks = []
    for tag, rec in recs.items():
        adm = (rec.get("admission") or {}).get("outcome")
        if adm != "fast":
            fallbacks.append(f"{tag}: {adm} ({(rec.get('admission') or {}).get('log')})")
            continue
        if not (rec.get("path") or {}).get("ok"):
            invalid.append(f"{tag}: path check failed: {rec.get('path')}")
        mixed = rec.get("mixed") or {}
        if not finite(mixed.get("clean")):
            invalid.append(f"{tag}: mixed clean statistic missing or nonfinite")
        for m in MUTANTS:
            v = mixed.get(m)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                invalid.append(f"{tag}: mixed mutant {m} missing or NaN")
            elif not v >= MIXED_BOUND:
                out.append(("FAIL", f"{tag}: mixed mutant {m} not caught ({v:.3g} < {MIXED_BOUND})"))
    rows = check_defects({t: r for t, r in recs.items() if (r.get("admission") or {}).get("outcome") == "fast"}, ("main", "small"), invalid, problems)
    for r in rows:
        bounds = MAIN_BOUNDS if r["build"] == "main" else small
        b = bounds[0] if r["stat"] == "bias" else bounds[1]
        if finite(r["value"]) and not abs(r["value"]) >= b:
            out.append(("FAIL", f"{r['item']}: {r['defect']} ({r['build']}) not caught: {r['stat']} {r['value']:.3g} < {b:.3g}"))
    hooks = [(t, r["hook"]) for t, r in recs.items() if "hook" in r]
    if len(hooks) != 1:
        problems.append(f"want exactly one hook-path record, found {len(hooks)}")
    else:
        t, h = hooks[0]
        ok = (h.get("fast") is True and len(h.get("natives_freed", [])) == 4 and h.get("derived_weight_cache_error") is True
              and len(h.get("buffers", [])) == 5 and len(h.get("forwards", [])) == 4
              and all(f.get("finite") and f.get("equal_to_runner") for f in h["forwards"]))
        if not ok:
            out.append(("FAIL", f"{t}: real quantization hook / forward check failed: {h}"))
    out += [("FAIL", f"false fallback on a clean held-out item: {f}") for f in fallbacks]
    out += [("INCOMPLETE", p) for p in problems] + [("INVALID", p) for p in invalid]
    notes.append(f"Part B: {len(recs)} of {len(planned)} items scored, {len(fallbacks)} fallbacks")
    return out


def write_summary(results: Path, verdict: str, verdicts: list, notes: list, art: dict) -> None:
    lines = [f"# M0e box smoke test: {verdict}", "",
             "This is a smoke test, not a fallback-rate estimate: zero failures in 20 held-out items bounds the per-item "
             "false-fallback rate only at 13.9 % (one-sided 95 %, independent items assumed).", "",
             f"M0E VERDICT {verdict} (exit {CODES[verdict]})", "",
             f"Small-build bounds (Part A): bias {art.get('bias')}, excess {art.get('excess')}", ""]
    lines += [f"- {v}: {why}" for v, why in verdicts] or ["- no finding"]
    lines += [""] + [f"- {n}" for n in notes]
    (results / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    (results / "summary.json").write_text(json.dumps({"verdict": verdict, "exit": CODES[verdict], "findings": verdicts, "notes": notes,
                                                      "part_a": art}, indent=1, default=str) + "\n")
    print(f"M0E VERDICT {verdict}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("part-a", "final"))
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    results = Path(a.results)
    if a.cmd == "part-a":
        code, art = part_a(results)
        print(f"PART A {('SEPARABLE' if code == 0 else 'NOT SEPARABLE' if code == 5 else 'INCOMPLETE' if code == 3 else 'INVALID')} "
              f"sha256 {(results / '10_part_a/small_bounds.sha256').read_text().strip()}")
        return code
    return final(results)


if __name__ == "__main__":
    sys.exit(main())
