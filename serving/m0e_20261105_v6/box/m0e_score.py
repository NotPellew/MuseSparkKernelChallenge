#!/usr/bin/env python3
"""Mechanical, fail-closed scorer for the M0e v2 box plan (PREREG_m0e.md section 4). Standard library only.

  python3 -I m0e_score.py warm   --results DIR   the warm-up gate (0 clean, 3 otherwise); run before Part A
  python3 -I m0e_score.py part-a --results DIR   derive and freeze the small-build bounds -> 10_part_a/small_bounds.json
  python3 -I m0e_score.py final  --results DIR   the verdict -> SUMMARY.md, summary.json

Every expectation is recomputed here from sealed constants; no producer conclusion (such as a path "ok") is trusted.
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
EXPECTED_PATCH_MD5 = "6afbe2f6bdd6579f4c71f4873abf3877"  # filled by tools/seal_v2.py before sealing
CUDA_SHA256 = "2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527"
CUDA_SHA1_TAG = "43628f2d"  # sha1(CUDA text)[:8], part of every extension name (tests/out/device_code_proof.json)
R = 4.0
MAIN_BOUNDS = (0.130, 2.70e-3)
MIXED_BOUND = 2.0**-4
REQUIRED = {"Q-expert": "bias", "K-expert": "bias", "K-expert-neg": "bias", "K-scale16": "excess", "O-group16": "excess"}
MUTANTS = ("drop_second_route", "weight_pairing", "expert_swap")
NATIVES = {"gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale"}
BUFFERS = sorted(f"_fast_moe_{n}" for n in ("w13_bank", "w2_bank", "w13_global_scale", "w2_global_scale", "norm_weight"))
HOOK_WIDTHS = [1, 8, 33, 400]
SEQUENCE = [["small", 32]] * 32 + [["main", 384], ["main", 384], ["main", 256]]
MAIN_DEFINES = ["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1"]
FAMILIES = {"LUT": [], "PRMT": ["-DOKC_PRMTSC=1"], "SC6": ["-DOKC_PRMTSC=1", "-DOKC_SC6W=1"]}
CODES = {"PASS": 0, "FAIL": 1, "INCOMPLETE": 3, "FETCH FAILED CLOSED": 4, "NOT SEPARABLE": 5, "INVALID": 7}
ORDER = ("FETCH FAILED CLOSED", "INCOMPLETE", "INVALID", "NOT SEPARABLE", "FAIL", "PASS")
# v4: the only rejections selftest.mixed_statistic can raise (patch.diff), as m0e_probe.py records them (prefix + message)
WITNESSES = frozenset("AdmissionRejected: mixed routes: " + m for m in (
    "nonfinite kernel output or reference", "a row without a local route is not exactly zero", "nonfinite statistic"))


def finite(*v) -> bool:
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)


def read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------------------------- expectations
def expected_builds(family: str) -> tuple:
    tail = ["-DOKC_MRND=2", "-DOKC_DET=1"]
    main = MAIN_DEFINES + FAMILIES[family] + tail
    small = MAIN_DEFINES + FAMILIES[family] + ["-DOKC_WGSDAI=0"] + tail
    return main, small


def expected_name(defines: list) -> str:
    d = list(defines) + ([] if "-DOKC_DQ7=1" in defines else ["-DOKC_DQ7=1"])
    tag = "_".join(x.replace("=", "").replace("-D", "").lower() for x in d) or "main"
    if len(tag) > 100:
        tag = "h" + hashlib.sha1(tag.encode()).hexdigest()[:16]
    return f"sgl_msfm_m0d_{CUDA_SHA1_TAG}_{tag}_sm90a"


def path_problems(path) -> list:
    """Recompute the path expectation from the recorded defines alone; [] if the record matches exactly."""
    if not isinstance(path, dict):
        return ["no path record"]
    fam = next((f for f in FAMILIES if [list(x) for x in expected_builds(f)] == path.get("defines")), None)
    out = []
    if fam is None:
        out.append(f"defines {path.get('defines')} are none of the expected scale families")
    elif path.get("names") != [expected_name(d) for d in expected_builds(fam)]:
        out.append(f"library names {path.get('names')} differ from the expected {fam} builds")
    if path.get("sequence") != SEQUENCE:
        out.append(f"launch sequence {str(path.get('sequence'))[:120]} != production order (32 x small 32, then main 384/384/256)")
    if path.get("cuda_sha256") != CUDA_SHA256:
        out.append(f"assembled CUDA {path.get('cuda_sha256')} is not M0d's")
    return out


def clean_problems(clean, bounds: dict) -> tuple:
    """(incomplete, invalid, fail) lists for a clean inventory: both builds, 32 finite blocks each, and within
    `bounds[build]` where a bound is given."""
    inc, inv, fail = [], [], []
    for b in ("small", "main"):
        blk = (clean or {}).get(b)
        if not isinstance(blk, dict) or len(blk.get("bias", [])) != 32 or len(blk.get("excess", [])) != 32:
            inc.append(f"clean {b} inventory missing or not 32 blocks")
            continue
        if not finite(*blk["bias"], *blk["excess"]):
            inv.append(f"clean {b} statistic not finite")
            continue
        if min(blk["excess"]) < 0:  # v4: excess is a norm (selftest.block_stats); a negative one is an impossible record
            inv.append(f"clean {b} excess {min(blk['excess'])} is negative (impossible: excess is a norm)")
            continue
        if bounds.get(b) is not None:
            bb, be = bounds[b]
            out = [i for i in range(32) if not (abs(blk["bias"][i]) < bb and blk["excess"][i] < be)]
            if out:
                fail.append(f"clean {b} blocks {out[:4]} outside the bounds on an admitted item")
    return inc, inv, fail


def hook_problems(h) -> list:
    if not isinstance(h, dict):
        return ["no hook record"]
    out = []
    if h.get("fast") is not True:
        out.append("the real hook did not take the fast path")
    nf = h.get("natives_freed")  # v6 sweep: the probe writes a list (m0e_probe.py:332); no other type stands in for it
    if not isinstance(nf, list) or set(nf) != NATIVES or len(nf) != 4:
        out.append(f"natives freed {h.get('natives_freed')} != the four checkpoint tensors")
    if h.get("buffers") != BUFFERS:
        out.append(f"buffers {h.get('buffers')} != {BUFFERS}")
    ur = h.get("update_refusal")  # v6 sweep: the probe records the patch's message string (m0e_probe.py:334)
    if not isinstance(ur, str) or "Online weight updates are not supported" not in ur:
        out.append("no rank-uniform update refusal on the hooked layer")
    fw = h.get("forwards") or []
    if [f.get("T") for f in fw] != HOOK_WIDTHS or not all(f.get("finite") is True and f.get("equal_to_runner") is True for f in fw):
        out.append(f"forwards {fw} != finite, runner-equal at T = {HOOK_WIDTHS}")
    return out


def memory_problems(rec) -> list:
    m, ph = rec.get("memory"), rec.get("phases")
    out = []
    if not isinstance(m, dict) or not all(isinstance(m.get(k), int) and m[k] >= 0 for k in ("max_allocated", "max_reserved", "allocated_end")):
        out.append("no torch memory record")
    if not isinstance(ph, dict) or not all(isinstance(ph.get(k), list) and all(finite(x) for x in ph[k]) for k in ("inverse_s", "reference_s")):
        out.append("no phase-time record")
    return out


def defect_problems(defects, builds: tuple) -> tuple:
    """(incomplete, invalid, rows): exactly one record per required (defect, build), none unplanned."""
    inc, inv, rows, seen = [], [], [], {}
    for d in defects or []:
        k = (d.get("defect"), d.get("build"))
        if k[0] not in REQUIRED or k[1] not in builds:
            inv.append(f"unplanned defect record {k}")
            continue
        if k in seen:
            inv.append(f"duplicate defect record {k}")
            continue
        seen[k] = d
    for name, stat in REQUIRED.items():
        for b in builds:
            d = seen.get((name, b))
            if d is None:
                inc.append(f"required defect {name} on the {b} build missing")
                continue
            if d.get("stat") != stat:
                inv.append(f"{name} ({b}) records statistic {d.get('stat')}, the plan assigns {stat}")
            if not dose_ok(d):
                inv.append(f"{name} ({b}) dose invalid: {d.get('dose')} same_build={d.get('same_build')}")
            if not finite(d.get(stat)):
                inv.append(f"{name} ({b}) statistic {stat} is not finite")
            other = "excess" if stat == "bias" else "bias"
            if not finite(d.get(other)):  # v4: the probe records both statistics of every defect (m0e_probe.py:254)
                inv.append(f"{name} ({b}) unselected statistic {other} = {d.get(other)} is missing or not finite")
            if finite(d.get("excess")) and d["excess"] < 0:  # v4: a norm (selftest.block_stats)
                inv.append(f"{name} ({b}) excess {d['excess']} is negative (impossible: excess is a norm)")
            rows.append({"defect": name, "build": b, "stat": stat, "value": d.get(stat)})
    return inc, inv, rows


def dose_ok(d: dict) -> bool:
    dose = d.get("dose") or {}
    if d.get("defect") == "Q-expert":
        return finite(dose.get("steps")) and 0.8 * 0.465 <= dose["steps"] <= 1.25 * 0.465
    if d.get("defect") == "K-scale16" and d.get("same_build") is not True:
        return False
    return finite(dose.get("rel")) and dose["rel"] > 0


# ------------------------------------------------------------------------------------------- stages
def load_stage(results: Path, d: str, stage: str, problems: list):
    if (results / d / "skipped").exists():
        problems.append(f"{d}: skipped ({(results / d / 'skipped').read_text().strip()[:120]})")
        return None
    rc = (results / d / "exitcode").read_text().strip() if (results / d / "exitcode").exists() else "missing"
    st = read_json(results / d / "run" / f"stage_{stage}.json")
    if rc != "0":
        problems.append(f"{d}: stage exit code {rc}")
    if not isinstance(st, dict):
        problems.append(f"{d}: no stage record")
        return None
    if st.get("verdict") != "DONE":
        problems.append(f"{d}: stage verdict {st.get('verdict')} ({str(st.get('error'))[:160]})")
    return st


def warm(results: Path) -> tuple:
    """(incomplete, invalid, fail) for the warm-up; any finding means no clean warm-up."""
    inc, inv, fail = [], [], []
    st = load_stage(results, "01_warm", "warm", inc)
    if st is None:
        return inc, inv, fail
    if not isinstance(st.get("built"), list) or len(st["built"]) != 2:  # v6 sweep: a list of the two builds (m0e_probe.py:385)
        inc.append(f"warm-up built {st.get('built')} libraries, want 2")
    sealed = {"small": None, "main": list(MAIN_BOUNDS), "mixed": MIXED_BOUND}
    if st.get("bounds_before") != sealed or st.get("bounds_after") != sealed or st.get("bounds_restored") is not True:
        inv.append(f"warm-up gate thresholds before {st.get('bounds_before')} / after {st.get('bounds_after')} are not the sealed "
                   f"{sealed} (small None, i.e. uncalibrated)")
    t = st.get("throwaway") or {}
    if (t.get("admission") or {}).get("outcome") != "fast":
        inc.append(f"warm-up admission {(t.get('admission') or {}).get('outcome')} (want fast with warm-up-only bounds)")
        return inc, inv, fail
    inv += [f"warm-up: {p}" for p in path_problems(t.get("path"))]
    i, v, _ = clean_problems(t.get("clean"), {})
    inc += [f"warm-up: {p}" for p in i]
    inv += [f"warm-up: {p}" for p in v]
    inc += [f"warm-up: {p}" for p in memory_problems(t)]
    fail += [f"warm-up hook: {p}" for p in hook_problems(t.get("hook"))]
    return inc, inv, fail


def load_items(results: Path, part: str, problems: list):
    planned = [it["tag"] for it in json.loads((MAN / "items.json").read_text())["items"] if it["part"] == part]
    d = "10_part_a" if part == "A" else "20_part_b"
    st = load_stage(results, d, "part_a" if part == "A" else "part_b", problems)
    if st is None:
        return planned, {}, None
    done = st.get("items_done", [])
    if len(done) != len(set(done)):
        problems.append(f"part {part}: duplicate items {sorted({t for t in done if done.count(t) > 1})}")
    if set(done) - set(planned):  # v4: the completed inventory must equal the planned one, not merely contain it
        problems.append(f"part {part}: unplanned items {sorted(set(done) - set(planned))} in items_done")
    if not isinstance(st.get("items_failed"), list):  # v5 sweep: the probe always writes it (m0e_probe.py:431)
        problems.append(f"part {part}: the stage record has no items_failed list (incomplete record)")
    for f in st.get("items_failed") or []:
        problems.append(f"part {part}: {f.get('item')} failed: {f.get('why')}")
    recs = {}
    for tag in planned:
        rec = read_json(results / d / "run" / "items" / f"{tag}.json")
        if tag not in done or rec is None:
            problems.append(f"part {part}: {tag} missing")
        elif rec.get("item") != tag:
            problems.append(f"part {part}: {tag}.json holds item {rec.get('item')}")
        else:
            recs[tag] = rec
    items_dir = results / d / "run" / "items"
    extra = sorted(set(p.stem for p in items_dir.glob("*.json")) - set(planned)) if items_dir.exists() else []
    if extra:
        problems.append(f"part {part}: unplanned items {extra}")
    return planned, recs, st


def part_a(results: Path, write: bool = True) -> tuple:
    inc, inv = [], []
    _, recs, _ = load_items(results, "A", inc)
    noise = {"bias": 0.0, "excess": 0.0}
    rows = []
    for tag, rec in recs.items():
        inv += [f"{tag}: {p}" for p in path_problems(rec.get("path"))]
        i, v, _ = clean_problems(rec.get("clean"), {})
        inc += [f"{tag}: {p}" for p in i]
        inv += [f"{tag}: {p}" for p in v]
        inc += [f"{tag}: {p}" for p in memory_problems(rec)]
        small = (rec.get("clean") or {}).get("small") or {}
        if finite(*small.get("bias", [math.nan]), *small.get("excess", [math.nan])):
            noise["bias"] = max(noise["bias"], max(abs(x) for x in small["bias"]))
            noise["excess"] = max(noise["excess"], max(small["excess"]))
        i, v, r = defect_problems(rec.get("defects"), ("small",))
        inc += [f"{tag}: {p}" for p in i]
        inv += [f"{tag}: {p}" for p in v]
        rows += r
    ident = {"patch_md5": (results / "patch_md5.txt").read_text().strip() if (results / "patch_md5.txt").exists() else None,
             "cuda_sha256": (results / "cuda_sha256.txt").read_text().strip() if (results / "cuda_sha256.txt").exists() else None}
    if ident["patch_md5"] != EXPECTED_PATCH_MD5 or ident["cuda_sha256"] != CUDA_SHA256:
        inv.append(f"run identity {ident} is not the sealed patch {EXPECTED_PATCH_MD5} with M0d's CUDA")
    art = {"rule": "bound = sqrt(N x D); if N == 0, bound = D / R; separable iff D / N >= R for both statistics", "R": R,
           "items": sorted(recs), **ident}
    separable = not inc and not inv
    for stat in ("bias", "excess"):
        # v4: |bias| (signed statistic); excess one-sided as the gate (excess < bound), never its absolute value. A negative
        # excess is already INVALID (defect_problems) and stays out of D, so the bound below is always a real number.
        vals = [abs(r["value"]) if stat == "bias" else r["value"] for r in rows
                if r["stat"] == stat and finite(r["value"]) and (stat == "bias" or r["value"] >= 0)]
        D, N = (min(vals) if vals else 0.0), noise[stat]
        ratio = D / N if N > 0 else (math.inf if D > 0 else 0.0)
        ok = D > 0 and ratio >= R
        art[stat] = {"N": N, "D": D, "ratio": ratio if math.isfinite(ratio) else "inf", "separates": ok,
                     "bound": math.sqrt(N * D) if N > 0 else D / R}
        separable = separable and ok
    art["separable"] = separable
    art["problems"], art["invalid"] = inc, inv
    code = 3 if inc else 7 if inv else 0 if separable else 5
    if write:
        d = results / "10_part_a"
        d.mkdir(parents=True, exist_ok=True)
        body = json.dumps(art, indent=1, sort_keys=True) + "\n"
        (d / "small_bounds.json").write_text(body)
        (d / "small_bounds.sha256").write_text(hashlib.sha256(body.encode()).hexdigest() + "\n")
    return code, art


def score_part_b(results: Path, art: dict, sealed_sha: str) -> list:
    inc, inv, out = [], [], []
    planned, recs, st = load_items(results, "B", inc)
    small = (art["bias"]["bound"], art["excess"]["bound"])
    if st is not None:
        if st.get("small_bounds") != list(small):
            inv.append(f"Part B ran with bounds {st.get('small_bounds')}, the artifact says {list(small)}")
        if st.get("bounds_sha256") != sealed_sha:
            inv.append(f"Part B consumed artifact hash {st.get('bounds_sha256')}, the frozen one is {sealed_sha}")
    hooks = 0
    for tag, rec in recs.items():
        adm = (rec.get("admission") or {}).get("outcome")
        inc += [f"{tag}: {p}" for p in memory_problems(rec)]
        if adm != "fast":
            out.append(("FAIL", f"false fallback on a clean held-out item: {tag}: {adm} ({(rec.get('admission') or {}).get('log')})"))
            continue
        inv += [f"{tag}: {p}" for p in path_problems(rec.get("path"))]
        i, v, f = clean_problems(rec.get("clean"), {"main": MAIN_BOUNDS, "small": small})
        inc += [f"{tag}: {p}" for p in i]
        inv += [f"{tag}: {p}" for p in v]
        out += [("FAIL", f"{tag}: {p}") for p in f]
        mixed = rec.get("mixed") or {}
        if not finite(mixed.get("clean")):
            inc.append(f"{tag}: mixed clean statistic missing or not finite")
        elif mixed["clean"] < 0:  # v4: a norm over positive route weights (selftest.mixed_statistic)
            inv.append(f"{tag}: mixed clean {mixed['clean']} is negative (impossible: the mixed statistic is a norm)")
        elif not mixed["clean"] < MIXED_BOUND:
            out.append(("FAIL", f"{tag}: mixed clean {mixed['clean']:.3g} >= {MIXED_BOUND} on an admitted item"))
        for m in MUTANTS:
            v = mixed.get(m)
            witness = mixed.get(m + "_witness")
            if witness is not None:  # v4: a rejection is exactly a None value with one of mixed_statistic's own witnesses
                if m in mixed and mixed[m] is None and witness in WITNESSES:  # v5 (Kimi 3): a RECORDED null, not absent
                    continue  # rejected by the statistic itself: detected, with its witness
                inv.append(f"{tag}: mixed mutant {m} = {v} with witness {str(witness)[:100]!r}: not a valid rejection record")
                continue
            if not finite(v):
                inv.append(f"{tag}: mixed mutant {m} = {v} without a rejection witness")
            elif v < 0:
                inv.append(f"{tag}: mixed mutant {m} = {v} is negative (impossible: the mixed statistic is a norm)")
            elif not v >= MIXED_BOUND:
                out.append(("FAIL", f"{tag}: mixed mutant {m} not caught ({v:.3g} < {MIXED_BOUND})"))
        i, v, rows = defect_problems(rec.get("defects"), ("main", "small"))
        inc += [f"{tag}: {p}" for p in i]
        inv += [f"{tag}: {p}" for p in v]
        for r in rows:
            b = (MAIN_BOUNDS if r["build"] == "main" else small)[0 if r["stat"] == "bias" else 1]
            x = abs(r["value"]) if r["stat"] == "bias" else r["value"]  # v4: one-sided for excess, as the gate
            if finite(r["value"]) and not x >= b:
                out.append(("FAIL", f"{tag}: {r['defect']} ({r['build']}) not caught: {r['stat']} {r['value']:.3g} < {b:.3g}"))
        if "hook" in rec:
            hooks += 1
            out += [("FAIL", f"{tag} hook: {p}") for p in hook_problems(rec["hook"])]
    if hooks != 1:
        inc.append(f"want exactly one hook-path record, found {hooks}")
    return out + [("INCOMPLETE", p) for p in inc] + [("INVALID", p) for p in inv]


def fetch_state(results: Path) -> list:
    fs = read_json(results / "fetch" / "fetch_state.json")
    if (results / "fetch" / "FETCH_ABORT.json").exists() or (isinstance(fs, dict) and fs.get("status") in ("refused", "aborted")):
        return [("FETCH FAILED CLOSED", f"the fetcher refused or aborted ({(fs or {}).get('status')})")]
    if not isinstance(fs, dict) or fs.get("status") != "complete":
        return [("INCOMPLETE", f"fetch state {(fs or {}).get('status') if isinstance(fs, dict) else 'missing'}, not complete")]
    return []


def nvml_ok(results: Path) -> bool:
    p = results / "nvml_memory.csv"
    if not p.exists():
        return False
    rows = [ln.split(",") for ln in p.read_text().splitlines() if ln.count(",") >= 3]
    return any(r[1].strip().split()[0].isdigit() for r in rows if r[1].strip())


def final(results: Path) -> int:
    v = fetch_state(results)
    rec = read_json(results / "cleanup_receipt.json") or {}
    if rec.get("verified") is not True:
        v.append(("INCOMPLETE", f"cleanup not verified: {rec or 'no receipt'}"))
    if not nvml_ok(results):
        v.append(("INCOMPLETE", "no NVML memory samples"))
    wi, wv, wf = warm(results)
    v += [("INCOMPLETE", p) for p in wi] + [("INVALID", p) for p in wv] + [("FAIL", p) for p in wf]
    code_a, art = part_a(results, write=False)
    sealed, sealed_sha = results / "10_part_a" / "small_bounds.json", None
    if sealed.exists():
        sealed_sha = hashlib.sha256(sealed.read_bytes()).hexdigest()
        want = (results / "10_part_a" / "small_bounds.sha256").read_text().strip() if (results / "10_part_a" / "small_bounds.sha256").exists() else None
        frozen = read_json(sealed)
        if sealed_sha != want or json.dumps(frozen, sort_keys=True) != json.dumps(json.loads(json.dumps(art, sort_keys=True)), sort_keys=True):
            v.append(("INVALID", "the frozen Part A artifact does not match its hash or its recomputation"))
    else:
        v.append(("INCOMPLETE", "no frozen Part A artifact"))
    v += [("INCOMPLETE", p) for p in art["problems"]] + [("INVALID", p) for p in art["invalid"]]
    part_b_ran = (results / "20_part_b" / "run").exists()
    if code_a == 5:
        v.append(("NOT SEPARABLE", f"small build: bias {art['bias']}, excess {art['excess']}"))
        if part_b_ran:
            v.append(("INVALID", "Part B ran although Part A did not separate"))
    elif code_a == 0:
        v += score_part_b(results, art, sealed_sha)
    verdict = next(x for x in ORDER if x in {k for k, _ in v} | {"PASS"})
    write_summary(results, verdict, v, art)
    return CODES[verdict]


def write_summary(results: Path, verdict: str, findings: list, art: dict) -> None:
    lines = [f"# M0e v2 box smoke test: {verdict}", "",
             "A smoke test, not a fallback-rate estimate: zero failures in 20 held-out items bounds the per-item false-fallback "
             "rate only at 13.9 % (one-sided 95 %, independent items assumed).", "",
             f"M0E VERDICT {verdict} (exit {CODES[verdict]})", "",
             f"Small-build bounds (Part A): bias {art.get('bias')}, excess {art.get('excess')}", ""]
    lines += [f"- {k}: {why}" for k, why in findings] or ["- no finding"]
    (results / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    (results / "summary.json").write_text(json.dumps({"verdict": verdict, "exit": CODES[verdict], "findings": findings, "part_a": art},
                                                     indent=1, default=str) + "\n")
    print(f"M0E VERDICT {verdict}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("warm", "part-a", "final"))
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    results = Path(a.results)
    if a.cmd == "warm":
        inc, inv, fail = warm(results)
        for p in inc + inv + fail:
            print(f"WARM {p}")
        print("WARM CLEAN" if not (inc or inv or fail) else "WARM NOT CLEAN")
        return 0 if not (inc or inv or fail) else 3
    if a.cmd == "part-a":
        code, art = part_a(results)
        word = {0: "SEPARABLE", 5: "NOT SEPARABLE", 3: "INCOMPLETE", 7: "INVALID"}[code]
        print(f"PART A {word} sha256 {(results / '10_part_a/small_bounds.sha256').read_text().strip()}")
        return code
    return final(results)


if __name__ == "__main__":
    sys.exit(main())
