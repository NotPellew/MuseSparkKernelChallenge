#!/usr/bin/env python3
"""XP3 v2 analysis + verdict (rules fixed in XP3V2_PREREG.md). CPU only.

  python3 xp3v2_analyze.py RESULTS_DIR [--seal-dir DIR]  -> verdict.json, xp3v2_cells.csv, xp3v2_report.md; last stdout line
                                                            `XP3V2 VERDICT <NAME> ...` or `XP3V2 INVALID ...`; exit 0 / 3

Nothing is trusted from a producer: schema, counts, finiteness, identities, the clock windows and the profile are all re-derived here.
Any gap makes the whole result INVALID (the unblessed clean headline is still written under `unblessed_clean_headline` for learning,
labelled as not a result). A missing or failed profile is such a gap (Yannic's standing both-arm nsys rule, fail-stop).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xp3v2_nsys_report as nr  # noqa: E402
import xp3v2_p4 as p4  # noqa: E402
import xp3v2_spec as S  # noqa: E402

ZEROS_MD5 = hashlib.md5(bytes(S.NMAX)).hexdigest()
HEADLINE_JUDGE = [(f"judge_bf16/{s}", u) for s in S.SIZE_NAMES for u in S.READERS]
HEADLINE_RANDOM = [(f"random/{s}", u) for s in S.SIZE_NAMES for u in S.READERS]


def finite_pos(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


# ------------------------------------------------------------------------------------------------ schema
def validate_receipt(raw, mode: str, block: int, reps: int, hw_csv_text: str | None = None) -> list:
    """never raises: a malformed receipt is a list of reasons"""
    try:
        return _validate_receipt(raw, mode, block, reps, hw_csv_text)
    except Exception as e:  # noqa: BLE001
        return [f"{mode}: malformed receipt ({type(e).__name__}: {e})"]


def _validate_receipt(raw: dict, mode: str, block: int, reps: int, hw_csv_text: str | None = None) -> list:
    """exact-schema validation of one process receipt (warm / measure / nsys). Returns a list of reasons (empty = valid)."""
    bad: list = []
    add = bad.append
    kinds = S.KINDS if mode != "nsys" else S.NSYS_KINDS
    if raw.get("schema") != S.SCHEMA or raw.get("status") != "COMPLETE" or raw.get("mode") != mode:
        return [f"{mode}: schema/status/mode wrong: {raw.get('schema')} {raw.get('status')} {raw.get('mode')} {str(raw.get('why'))[:200]}"]
    if mode == "measure" and raw.get("block") != block:
        add(f"{mode}: block {raw.get('block')} != {block}")
    if raw.get("reps") != reps:
        add(f"{mode}: reps {raw.get('reps')} != {reps}")
    cap = raw.get("capability", {})
    if not (cap.get("call_rc") == 0 and cap.get("vmm_rc") == 0 and cap.get("vmm_value") == 1 and cap.get("comp_rc") == 0
            and cap.get("comp_value") == 1 and all(cap.get(f"{k}_rc") == 0 and isinstance(cap.get(k), int) and cap.get(k) > 0
                                                  for k in ("gran_min_ord", "gran_rec_ord", "gran_min_comp", "gran_rec_comp"))):
        add(f"{mode}: capability gate fields not all success: {cap}")
    dev = raw.get("device", {})
    if "H200" not in str(dev.get("name")) or dev.get("cc") != [9, 0] or dev.get("sms") != S.SMS_EXPECTED:
        add(f"{mode}: device identity {dev}")
    uu = str(dev.get("uuid", "None")).lower().replace("gpu-", "")
    if hw_csv_text is not None and uu not in ("none", "") and uu not in hw_csv_text.lower():
        add(f"{mode}: torch device uuid {uu} not in the hardware receipt")
    bn = raw.get("binaries", {})
    for key in ("so1", "so3"):
        ids = [bn.get(ph, {}).get(key, {}) for ph in ("before", "loaded", "after")]
        if not all(i.get("md5_ok") is True for i in ids) or len({i.get("md5") for i in ids}) != 1:
            add(f"{mode}: {key} md5 identity before/loaded/after not clean: {ids}")
        if not all(i.get("mapped_in_process") is True for i in ids[1:]):
            add(f"{mode}: {key} not mapped in the process after load / at exit")
    lay = raw.get("layout", {})
    if (lay.get("sizeof_prop"), lay.get("alloc_flags_offset"), lay.get("comp_generic"), lay.get("cuda_error_not_supported")) != (32, 24, 1, 801):
        add(f"{mode}: helper header layout receipt {lay}")
    data = raw.get("data", {})
    if data.get("zeros", {}).get("md5") != ZEROS_MD5:
        add(f"{mode}: zeros dataset md5 wrong")
    for ds in S.DATASETS:
        d = data.get(ds, {})
        if not (isinstance(d.get("md5"), str) and len(d["md5"]) == 32 and d.get("bytes") == S.NMAX):
            add(f"{mode}: dataset {ds} descriptor invalid")
    jd = data.get("judge_bf16", {})
    if not (finite_pos(jd.get("entropy_bits_even_bytes")) and finite_pos(jd.get("entropy_bits_odd_bytes"))):
        add(f"{mode}: judge dataset entropy descriptors missing/non-finite")
    # allocations: 3 datasets x kinds
    want_alloc = {(ds, k) for ds in S.DATASETS for k in kinds}
    rows = raw.get("alloc", [])
    if len(rows) != len(want_alloc) or {(r.get("dataset"), r.get("kind")) for r in rows} != want_alloc:
        add(f"{mode}: allocation rows {len(rows)} != {len(want_alloc)} or wrong set")
    for r in rows:
        want = 1 if r.get("kind") == "C" else 0
        if not (r.get("rc") == 0 and r.get("stage") == 0 and r.get("rollback_failures") == 0 and r.get("granted") == want
                and r.get("requested") == want and isinstance(r.get("rounded"), int) and r["rounded"] >= S.NMAX
                and isinstance(r.get("gran"), int) and r["gran"] > 0 and r["rounded"] % r["gran"] == 0):
            add(f"{mode}: allocation row not clean: {r}")
    for phase in ("byte_checks_pre", "byte_checks_post"):
        br = raw.get(phase, [])
        if len(br) != len(want_alloc) or {(r.get("dataset"), r.get("kind")) for r in br} != want_alloc \
                or not all(r.get("bytes_identical") is True for r in br):
            add(f"{mode}: {phase} incomplete or not byte-identical ({len(br)} rows)")
    # numerics: 54 (or 36) rows per phase
    arms = raw.get("reader_arms", {})
    for phase in ("numerics_pre", "numerics_post"):
        nr_ = raw.get(phase, [])
        want = {(ds, sz, u, k) for ds in S.DATASETS for sz in S.SIZE_NAMES for u in S.READERS for k in kinds}
        got = {(r.get("dataset"), r.get("size"), r.get("U"), r.get("kind")) for r in nr_}
        if len(nr_) != len(want) or got != want:
            add(f"{mode}: {phase} has {len(nr_)} rows / wrong coverage (expected {len(want)})")
        for r in nr_:
            grid_ok = str(r.get("U")) in arms and r.get("grid") == arms[str(r["U"])].get("grid")
            zero_ok = (r.get("zero_partials_ok") is True) if r.get("dataset") == "zeros" else (r.get("zero_partials_ok") is None)
            if not (r.get("ok") is True and r.get("got") == r.get("want") and isinstance(r.get("got"), int)
                    and r.get("tail_untouched") is True and zero_ok and grid_ok):
                add(f"{mode}: {phase} row not clean: {r}")
                break
    cl = raw.get("cleanup", {})
    nb = len(want_alloc)
    if not (cl.get("all_ok") is True and not cl.get("errors") and cl.get("graphs_reset") == len(S.DATASETS) * len(S.SIZES) * len(S.READERS) * len(kinds)
            and len(cl.get("vmm", {}).get("buffers", [])) == nb
            and all(b.get("unmap") == 0 and b.get("addrfree") == 0 and b.get("release") == 0 for b in cl.get("vmm", {}).get("buffers", []))):
        add(f"{mode}: cleanup receipt not clean: {str(cl)[:300]}")
    w = raw.get("window", {})
    if not (finite_pos(w.get("start_epoch")) and finite_pos(w.get("end_epoch")) and w["end_epoch"] > w["start_epoch"]):
        add(f"{mode}: window markers invalid")
    if mode != "nsys":
        cells = raw.get("cells", {})
        if set(cells) != set(S.cell_keys()):
            add(f"{mode}: cell set {sorted(cells)} != the 9 expected")
        for key in S.cell_keys():
            c = cells.get(key, {})
            if c.get("bytes") != S.SIZE_BYTES[key.split("/")[1]]:
                add(f"{mode}: {key} bytes {c.get('bytes')}")
            ser = c.get("cold_gross_us", {})
            if set(ser) != set(S.series_names()):
                add(f"{mode}: {key} series {sorted(ser)}")
                continue
            for n, v in ser.items():
                if not (isinstance(v, list) and len(v) == reps and all(finite_pos(x) and x < 1e6 for x in v)):
                    add(f"{mode}: {key}/{n} samples: count {len(v) if isinstance(v, list) else v}, not {reps} finite positive values")
    return bad


# ------------------------------------------------------------------------------------------------ statistics
def unit_ratios(num, den):
    """balanced AB/BA pairs as units: geometric mean of the two adjacent per-rep ratios (reps 2k, 2k+1)"""
    r = [a / b for a, b in zip(num, den)]
    return [math.sqrt(r[i] * r[i + 1]) for i in range(0, len(r) - 1, 2)]


def boot_ci(units, lo=2.5, hi=97.5):
    import numpy as np
    a = np.asarray(units, dtype=float)
    rng = np.random.default_rng(S.BOOT_SEED)
    meds = np.median(a[rng.integers(0, a.size, size=(S.BOOT, a.size))], axis=1)
    return float(np.percentile(meds, lo)), float(np.percentile(meds, hi))


def cls_c(lo, hi):
    if hi < 1 - S.BAND:
        return "FASTER"
    if lo > 1 + S.BAND:
        return "SLOWER"
    if lo >= 1 - S.BAND and hi <= 1 + S.BAND:
        return "EQUIVALENT"
    return "UNRESOLVED"


def combine(c1, c2):
    return c1 if c1 == c2 else "UNRESOLVED"


# ------------------------------------------------------------------------------------------------ main analysis
def read_json(p: Path):
    return json.loads(p.read_text())


def analyze(res: Path, seal_dir: Path | None = None) -> tuple[dict, list]:
    res = Path(res)
    invalid: list = []
    cells: list = []
    out: dict = {"invalid": invalid}

    def grab(name):
        try:
            return read_json(res / name)
        except Exception as e:  # noqa: BLE001
            invalid.append(f"{name} unreadable: {type(e).__name__}: {e}")
            return None

    hw_txt = (res / "hw_receipt.csv").read_text() if (res / "hw_receipt.csv").exists() else None
    if hw_txt is None or "H200" not in hw_txt:
        invalid.append("hw_receipt.csv missing or not an H200")
    build = grab("build_receipt.json")
    closure = grab("closure_receipts.json")
    if closure is not None and not (closure.get("before", {}).get("ok") is True and closure.get("after", {}).get("ok") is True):
        invalid.append(f"closure receipts not clean: {closure}")
    if build is not None:
        if not (build.get("sass_gate", {}).get("pass") is True and "V13.0.88" in build.get("nvcc_version", "")):
            invalid.append(f"build receipt: SASS gate / nvcc version not clean: {build.get('sass_gate', {}).get('errors')}")
    warm = grab("warm_receipt.json")
    if warm is not None:
        invalid += validate_receipt(warm, "warm", 0, S.WARM_PROCESS_REPS, hw_txt)
    raws, p4s = {}, {}
    for b in (1, 2):
        r = grab(f"raw_B{b}.json")
        if r is not None:
            bad = validate_receipt(r, "measure", b, S.REPS, hw_txt)
            invalid += bad
            raws[b] = r
        w = res / f"window_B{b}.json"
        p4s[b] = p4.check(res / f"smi_B{b}.csv", w)
        if p4s[b]["verdict"] != "VALID":
            invalid.append(f"P4 B{b}: {p4s[b]['verdict']}: {'; '.join(p4s[b]['reasons'])}")
    nsys_receipt = grab("nsys_receipt.json")
    if nsys_receipt is not None:
        invalid += validate_receipt(nsys_receipt, "nsys", 0, S.NSYS_REPS, hw_txt)
    p4n = p4.check(res / "smi_nsys.csv", res / "window_nsys.json")
    if p4n["verdict"] != "VALID":
        invalid.append(f"P4 nsys: {p4n['verdict']}: {'; '.join(p4n['reasons'])}")
    prof = nr.evaluate(res)
    if prof["status"] != "PASS":
        invalid.append("PROFILE: " + "; ".join(prof["failures"][:5]))
    out["profile"] = {k: v for k, v in prof.items() if not k.startswith("_") and k != "cells"}
    out["profile_kernel_ratio_C_over_O1"] = prof.get("kernel_ratio_C_over_O1")
    # cross-process identities
    recs = [x for x in (warm, raws.get(1), raws.get(2), nsys_receipt) if x]
    if build is not None:
        for x in recs:
            for key, bkey in (("so1", "xp1_so_md5"), ("so3", "vmm_so_md5")):
                if x.get("binaries", {}).get("loaded", {}).get(key, {}).get("md5") != build.get(bkey):
                    invalid.append(f"{x.get('tag')}: {key} md5 differs from the build receipt")
    for ds in ("random", "judge_bf16"):
        if len({x.get("data", {}).get(ds, {}).get("md5") for x in recs}) > 1:
            invalid.append(f"dataset {ds} bytes differ between processes")
    for field in ("runner_md5", "spec_md5", "reference_py_md5", "checks_py_md5"):
        if len({x.get(field) for x in recs}) > 1:
            invalid.append(f"{field} differs between processes")
    if seal_dir is not None and recs:
        pins = {}
        for line in (seal_dir / "MD5SUMS").read_text().splitlines():
            if line.strip():
                h, n = line.split(None, 1)
                pins[n.strip()] = h
        for field, rel in (("runner_md5", "xp3v2_run.py"), ("spec_md5", "xp3v2_spec.py"), ("reference_py_md5", "../../../../reference.py"),
                           ("checks_py_md5", "../../../../checks.py")):
            if any(x.get(field) != pins.get(rel) for x in recs):
                invalid.append(f"{field} does not match the sealed manifest entry {rel}")
    # ---- statistics (only on structurally valid blocks)
    below = []
    if len(raws) == 2 and not any(i.startswith(("measure", "warm")) for i in invalid):
        for b, d in sorted(raws.items()):
            for key, c in d["cells"].items():
                ds, size = key.split("/")
                floor_us = c["bytes"] / S.FLOOR_BPS * 1e6
                for u in S.READERS:
                    o1, o2, cc = (c["cold_gross_us"][f"U{u}_{k}"] for k in S.KINDS)
                    row = {"block": b, "dataset": ds, "size": size, "U": u, "o1_us": round(statistics.median(o1), 3),
                           "o2_us": round(statistics.median(o2), 3), "c_us": round(statistics.median(cc), 3), "floor_us": round(floor_us, 3)}
                    aa_u, c_u = unit_ratios(o2, o1), unit_ratios(cc, o1)
                    aa_lo, aa_hi = boot_ci(aa_u)
                    aa_med = statistics.median(aa_u)
                    c_lo, c_hi = boot_ci(c_u)
                    c_med = statistics.median(c_u)
                    if abs(aa_med - 1) > S.AA_BAND:
                        invalid.append(f"A/A B{b} {key} U{u}: median {aa_med:.4f} outside 1 +- {S.AA_BAND}")
                    noise = "NOISE_OK" if (aa_lo >= 1 - S.AA_BAND and aa_hi <= 1 + S.AA_BAND) else "NOISE_UNRESOLVED"
                    cc_class = cls_c(c_lo, c_hi)
                    row.update(aa_med=round(aa_med, 4), aa_lo=round(aa_lo, 4), aa_hi=round(aa_hi, 4), noise=noise,
                               c_med=round(c_med, 4), c_lo=round(c_lo, 4), c_hi=round(c_hi, 4), c_class_raw=cc_class,
                               cell_class=cc_class if noise == "NOISE_OK" else "UNRESOLVED", n_units=len(c_u))
                    cells.append(row)
                    for nm, v in (("O1", o1), ("O2", o2)):
                        if statistics.median(v) < floor_us:
                            invalid.append(f"FLOOR B{b} {key} U{u} {nm}: gross median {statistics.median(v):.2f} us < {floor_us:.2f} us (physically impossible)")
                    if statistics.median(cc) < floor_us:
                        below.append(f"B{b} {key} U{u}: compressible arm gross median {statistics.median(cc):.2f} us is BELOW the uncompressed "
                                     f"4.8 TB/s floor {floor_us:.2f} us (INFERRED fewer physical bytes; not a measured ratio)")

    def cell_class(key, u):
        cs = [next(r for r in cells if r["block"] == b and f"{r['dataset']}/{r['size']}" == key and r["U"] == u) for b in (1, 2)]
        return combine(cs[0]["cell_class"], cs[1]["cell_class"])

    headline = None
    if cells:
        z = [cell_class(k, u) for k, u in S.engage_cells()]
        rnd = [cell_class(k, u) for k, u in HEADLINE_RANDOM]
        jd = [cell_class(k, u) for k, u in HEADLINE_JUDGE]
        out.update(zeros_control=z, random_control=rnd, judge_bf16=jd, compressible_below_uncompressed_floor=below[:12])
        if all(c == "FASTER" for c in z):
            zc = "ENGAGED"
        elif all(c == "EQUIVALENT" for c in z):
            zc = "NO_ENGAGEMENT"
        else:
            zc = "CONTROL_UNRESOLVED"
        out["zeros_status"] = zc
        if zc != "ENGAGED":
            headline = zc
        elif any(c in ("FASTER", "SLOWER") for c in rnd):
            headline = "CONFOUNDED"
        elif any(c == "UNRESOLVED" for c in rnd):
            headline = "NEGATIVE_CONTROL_UNRESOLVED"
        else:
            jset = set(jd)
            if "UNRESOLVED" in jset:
                headline = "COMP_UNRESOLVED"
            elif len(jset) == 1:
                headline = {"EQUIVALENT": "COMP_EQUIVALENT", "FASTER": "COMP_FASTER", "SLOWER": "COMP_SLOWER"}[next(iter(jset))]
            else:
                headline = "COMP_MIXED"
    if invalid or not cells:
        out["unblessed_clean_headline"] = headline
        out["verdict"] = "INVALID"
    else:
        out["verdict"] = headline
    out["p4"] = {"B1": p4s.get(1), "B2": p4s.get(2), "nsys": p4n}
    return out, cells


def write_report(res: Path, out: dict, cells: list):
    res = Path(res)
    (res / "verdict.json").write_text(json.dumps(out, indent=1, sort_keys=True, allow_nan=False, default=str))
    if cells:
        with open(res / "xp3v2_cells.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cells[0]))
            w.writeheader()
            w.writerows(cells)
    L = [f"# XP3 v2 report (script-derived; band +-{S.BAND}, A/A noise band +-{S.AA_BAND}, ratios are GROSS event intervals)", "",
         f"**VERDICT: {out['verdict']}**", ""]
    if out["invalid"]:
        L += ["## INVALID reasons"] + [f"- {x}" for x in out["invalid"][:40]] + [""]
        if out.get("unblessed_clean_headline"):
            L += [f"(unblessed clean-only headline, NOT a result: {out['unblessed_clean_headline']})", ""]
    if "judge_bf16" in out:
        L += ["## Controls and the question (both blocks must agree per cell)", "",
              f"- zeros positive control ({len(out['zeros_control'])} cells, sizes >= 37.7 MB): {out['zeros_control']} -> {out['zeros_status']}",
              f"- random-byte negative control ({len(out['random_control'])} cells): {out['random_control']}",
              f"- judge BF16 pooler bytes, the question ({len(out['judge_bf16'])} cells): {out['judge_bf16']}", ""]
    if out.get("compressible_below_uncompressed_floor"):
        L += ["## Compressible arms below the uncompressed floor", ""] + [f"- {x}" for x in out["compressible_below_uncompressed_floor"]] + [""]
    L += ["## Cells (block 1; ratio = X / O1 per balanced pair; AA = O2/O1, CvO = C/O1)", "",
          "| dataset | size | U | O1 us | C us | AA med [CI] | noise | C/O1 med [CI] | cell class |", "|---|---|---|---|---|---|---|---|---|"]
    for r in cells:
        if r["block"] == 1:
            L.append(f"| {r['dataset']} | {r['size']} | {r['U']} | {r['o1_us']} | {r['c_us']} | {r['aa_med']} [{r['aa_lo']}, {r['aa_hi']}] | "
                     f"{r['noise']} | {r['c_med']} [{r['c_lo']}, {r['c_hi']}] | {r['cell_class']} |")
    L += ["", "Gross intervals include a fixed event/graph-launch overhead that is NOT subtracted: ratios are diluted toward 1, so FASTER/SLOWER are "
          "conservative and EQUIVALENT is weaker than the +-3% band suggests (see the prereg and the nsys kernel-only ratios)."]
    (res / "xp3v2_report.md").write_text("\n".join(L) + "\n")


def main():
    res = Path(sys.argv[1])
    seal = Path(sys.argv[sys.argv.index("--seal-dir") + 1]) if "--seal-dir" in sys.argv else HERE
    out, cells = analyze(res, seal)
    write_report(res, out, cells)
    if out["verdict"] == "INVALID":
        print(f"XP3V2 INVALID {'; '.join(out['invalid'][:3])}", flush=True)
        sys.exit(3)
    print(f"XP3V2 VERDICT {out['verdict']} zeros={out['zeros_control']} random={out['random_control']} judge={out['judge_bf16']}", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
