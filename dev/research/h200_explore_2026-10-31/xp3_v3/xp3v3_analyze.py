#!/usr/bin/env python3
"""XP3 v3 analysis + verdict. Identical to the sealed XP3 v2 analysis (pinned and IMPORTED for validate_receipt, the balanced-unit bootstrap, the cell classes and
the headline helper constants) except: (1) the profile check is the v3 F2 repair (`xp3v3_nsys_report`, which also binds the trace to the run's H200 receipt),
(2) the sealed-manifest pins of the runner/spec point at the pinned xp3_v2 files, (3) output names say XP3V3.

  python3 xp3v3_analyze.py RESULTS_DIR [--seal-dir DIR]  -> verdict.json, xp3v3_cells.csv, xp3v3_report.md; last stdout line
                                                            `XP3V3 VERDICT <NAME> ...` or `XP3V3 INVALID ...`; exit 0 / 3
Interpretation limit (prereg A5): EQUIVALENT bounds the GROSS event interval (fixed event/graph overhead included) to +-3%; it does NOT bound the device-kernel
effect to +-3%. NO_ENGAGEMENT is the absence of a detectable gross zeros advantage, not counter evidence that compression never engaged.
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "xp3_v2"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(V2))
import xp3v2_p4 as p4  # noqa: E402
import xp3v2_spec as S  # noqa: E402
import xp3v3_nsys_report as nr  # noqa: E402
from xp3v2_analyze import (HEADLINE_JUDGE, HEADLINE_RANDOM, ZEROS_MD5, boot_ci, cls_c, combine, finite_pos, read_json,  # noqa: E402,F401
                           unit_ratios, validate_receipt)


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
        for field, rel in (("runner_md5", "../xp3_v2/xp3v2_run.py"), ("spec_md5", "../xp3_v2/xp3v2_spec.py"), ("reference_py_md5", "../../../../reference.py"),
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
        with open(res / "xp3v3_cells.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cells[0]))
            w.writeheader()
            w.writerows(cells)
    L = [f"# XP3 v3 report (script-derived; band +-{S.BAND}, A/A noise band +-{S.AA_BAND}, ratios are GROSS event intervals)", "",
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
    (res / "xp3v3_report.md").write_text("\n".join(L) + "\n")


def main():
    res = Path(sys.argv[1])
    seal = Path(sys.argv[sys.argv.index("--seal-dir") + 1]) if "--seal-dir" in sys.argv else HERE
    out, cells = analyze(res, seal)
    write_report(res, out, cells)
    if out["verdict"] == "INVALID":
        print(f"XP3V3 INVALID {'; '.join(out['invalid'][:3])}", flush=True)
        sys.exit(3)
    print(f"XP3V3 VERDICT {out['verdict']} zeros={out['zeros_control']} random={out['random_control']} judge={out['judge_bf16']}", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
