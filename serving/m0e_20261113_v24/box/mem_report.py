#!/usr/bin/env python3
"""v24 memory part: the plain report (REPORT ONLY: it never gates stage 2b or 3; stdlib only; on the box after the stage
verdicts, and on the PC). DECISION_fable.md section 7: three pre-registered lines, every value derived here from the
probe's RAW snapshots (box/mem_probe.py); no derived summary is read or re-checked.

  python3 -I mem_report.py --results DIR (--write | --out NEW_DIR)

Reads 60_memory/<arm>/run/mem_<arm>.json for arm = stock, v2c, v2d. Per arm, from its raw snapshots:
  stranded = P2e.reserved - P2e.allocated          (the bytes the allocator holds but no tensor uses)
  sglang   = P0.free - P2e.free                    (what SGLang's own accounting sees: free memory before and after, both
                                                    after empty_cache)
  hook     = the median of the per-layer hook seconds
  counts   = fast / stock / SC6 layers (SC6: a fast layer whose recorded kernel defines hold -DWGS_SC6_SCALES=1), shown for
             every arm (Opus's v2d review, N2: a stock or non-SC6 layer changes both predictions, 224 instead of 232 MiB
             stranded and 0 instead of -24 MiB); REPORT ONLY: the counts gate nothing beyond the fast-path rule below
Usable (else INCOMPLETE): each arm's record present and readable, no error, not stopped, cuBLAS pre-created, the four
snapshots each with non-negative integer allocated / reserved / free; the prepared layers equal the loaded and the planned ones, the
same N consecutive layers in all three arms, N >= 12; each arm's 14 patch-touched files as imported are its tree's (stock:
297e54fd's, the 11 added absent; v2c: manifest/tree_v2c.md5; v2d: manifest/tree_m0e.md5); the switch on in v2c and v2d;
every layer on the fast path in v2c and v2d and none in stock (a layer that fell back to stock Marlin would make v2d look
like stock, which would pass line 2 for the wrong reason).
The three lines, written down before the run (PREREG_m0e.md section 0.M):
  1  v2c, the positive control: stranded within 10 % of (N - 1) x 232 MiB + 99 MiB. If not: the measurement is
     INCOMPLETE, not a pass.
  2  v2d: sglang <= stock's sglang + 0.25 GiB, and stranded <= stock's stranded + 0.25 GiB.
  3  load time: v2d's hook <= 1.15 x v2c's hook.
Memory: INCOMPLETE if any arm is unusable or line 1 fails; else PASS if lines 2 and 3 hold, else FAIL.
Exit: 0 PASS, 1 FAIL, 3 INCOMPLETE, 2 usage (the launcher records it and goes on: report only).
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

PKT = Path(__file__).resolve().parents[1]
MiB, GiB = 1 << 20, 1 << 30
ARMS = ("stock", "v2c", "v2d")
SNAPS = ("P0", "P1", "P2", "P2e")
RAW = ("allocated", "reserved", "free")
N_MIN = 12
SC6_DEFINE = "-DWGS_SC6_SCALES=1"


def md5_map(rel: str) -> dict:
    return {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in (PKT / rel).read_text().splitlines() if "  " in ln}


def expected_tree(arm: str) -> dict:
    v2d = md5_map("manifest/tree_m0e.md5")
    if arm == "v2d":
        return v2d
    if arm == "v2c":
        return md5_map("manifest/tree_v2c.md5")
    base = md5_map("manifest/base_297e54fd.md5")
    return {k: base.get(k) for k in v2d}


def is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def arm_values(results: Path, arm: str, reasons: list):
    """The arm's derived values from its raw readings, or None (with reasons) when they are not usable."""
    try:
        r = json.loads((results / "60_memory" / arm / "run" / f"mem_{arm}.json").read_text())
    except (OSError, ValueError) as exc:
        reasons.append(f"{arm}: no readable record ({type(exc).__name__})")
        return None
    if not isinstance(r, dict):
        reasons.append(f"{arm}: the record is not an object")
        return None
    bad = []
    if r.get("error") or "stopped" not in r or r["stopped"] is not None:
        bad.append(f"error / stopped (or no stop record): {r.get('error') or r.get('stopped')}"[:160])
    if r.get("arm") != arm or r.get("cublas_prewarmed") is not True:
        bad.append("not this arm's record, or cuBLAS not pre-created")
    snaps = r.get("snapshots") if isinstance(r.get("snapshots"), dict) else {}
    for s in SNAPS:
        v = snaps.get(s)
        if not (isinstance(v, dict) and all(is_int(v.get(k)) and v[k] >= 0 for k in RAW)):
            bad.append(f"snapshot {s} missing, or a reading not a non-negative integer")
    pl = r.get("per_layer") if isinstance(r.get("per_layer"), list) else []
    layers = [x.get("layer") if isinstance(x, dict) else None for x in pl]
    secs = [x.get("hook_s") if isinstance(x, dict) else None for x in pl]
    ints = all(isinstance(x, list) and all(is_int(L) for L in x) for x in (layers, r.get("layers_loaded"), r.get("layers_planned")))
    if not (ints and layers and layers == r.get("layers_loaded") == r.get("layers_planned")
            and layers == list(range(layers[0], layers[0] + len(layers))) and len(layers) >= N_MIN):
        bad.append(f"layers prepared {layers[:3]}..: not the planned, loaded, consecutive >= {N_MIN}")
    if not all(isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) and t >= 0 for t in secs):
        bad.append("a hook time is missing, negative or not finite")
    if r.get("tree_files") != expected_tree(arm):
        bad.append("the patch-touched files as imported are not this arm's tree")
    if arm != "stock" and r.get("switch_on") is not True:
        bad.append("the fast-MoE switch was not on")
    fast = [x.get("fast") if isinstance(x, dict) else None for x in pl]
    if not pl or fast != [arm != "stock"] * len(pl):
        bad.append("not every layer on the fast path" if arm != "stock" else "a stock layer reports the fast path")
    if bad:
        reasons += [f"{arm}: {b}" for b in bad]
        return None
    s = snaps
    return {"layers": layers, "N": len(layers), "stranded": s["P2e"]["reserved"] - s["P2e"]["allocated"],
            "sglang": s["P0"]["free"] - s["P2e"]["free"], "hook": statistics.median(secs),
            "hook_mean": sum(secs) / len(secs),
            "inactive_split_P2e": s["P2e"].get("inactive_split_bytes"), "torch": r.get("torch_version"),
            "alloc_conf": r.get("pytorch_cuda_alloc_conf")}


def layer_counts(results: Path, arm: str):
    """{fast, stock, sc6, other} layers of the arm's record, read tolerantly (also from a record that is not usable, where
    they matter most: a fallback layer makes v2c or v2d unusable); None if there is no readable record. Report only."""
    try:
        r = json.loads((results / "60_memory" / arm / "run" / f"mem_{arm}.json").read_text())
    except (OSError, ValueError):
        return None
    pl = r.get("per_layer") if isinstance(r, dict) and isinstance(r.get("per_layer"), list) else []
    pl = [x for x in pl if isinstance(x, dict)]
    return {"fast": sum(1 for x in pl if x.get("fast") is True), "stock": sum(1 for x in pl if x.get("fast") is False),
            "sc6": sum(1 for x in pl if x.get("fast") is True and isinstance(x.get("defines"), list) and SC6_DEFINE in x["defines"]),
            "other": sum(1 for x in pl if x.get("fast") not in (True, False))}


def report(results: Path) -> dict:
    reasons = []
    v = {a: arm_values(results, a, reasons) for a in ARMS}
    lines, status = [], "INCOMPLETE"
    if all(v.values()):
        if not v["stock"]["layers"] == v["v2c"]["layers"] == v["v2d"]["layers"]:
            reasons.append("the arms prepared different layers")
    if not reasons:
        s, c, d = v["stock"], v["v2c"], v["v2d"]
        n = s["N"]
        exp = (n - 1) * 232 * MiB + 99 * MiB
        l1 = abs(c["stranded"] - exp) <= 0.10 * exp
        lines.append(f"1 v2c positive control: stranded {c['stranded'] / MiB:.1f} MiB vs (N-1) x 232 + 99 = {exp / MiB:.0f} MiB "
                     f"(N = {n}) +-10 %: {'SHOWN' if l1 else 'NOT SHOWN (the measurement is INCOMPLETE, not a pass)'}")
        l2a = d["sglang"] <= s["sglang"] + 0.25 * GiB
        l2b = d["stranded"] <= s["stranded"] + 0.25 * GiB
        lines.append(f"2 v2d: SGLang's number {d['sglang'] / GiB:.3f} GiB vs stock {s['sglang'] / GiB:.3f} + 0.25 "
                     f"({'ok' if l2a else 'OVER'}); stranded {d['stranded'] / MiB:.1f} MiB vs stock {s['stranded'] / MiB:.1f} MiB + 0.25 GiB "
                     f"({'ok' if l2b else 'OVER'}): {'PASS' if l2a and l2b else 'FAIL'} "
                     f"(expected about stock - N x 24 MiB + 157 MiB = {(s['sglang'] - n * 24 * MiB + 157 * MiB) / GiB:.3f} GiB)")
        l3 = d["hook"] <= 1.15 * c["hook"]
        lines.append(f"3 load time: v2d's median hook {d['hook']:.3f} s/layer vs 1.15 x v2c's {c['hook']:.3f}: {'PASS' if l3 else 'FAIL'}")
        status = "INCOMPLETE" if not l1 else ("PASS" if l2a and l2b and l3 else "FAIL")
    # report only (Opus's v2d review, N2): shown for every arm whose record is usable, whatever the status; decides nothing
    counts = {a: k for a in ARMS if (k := layer_counts(results, a)) is not None}
    counts_line = ("layers fast / stock / SC6 (report only): "
                   + "; ".join(f"{a} {k['fast']} / {k['stock']} / {k['sc6']}" + (f" (+{k['other']} unreadable)" if k["other"] else "")
                               for a, k in counts.items())
                   + " (a non-SC6 fast layer strands 224, not 232 MiB, and saves 0, not 24 MiB: Opus N2)") if counts else ""
    return {"part": "memory (report only)", "results": str(results), "status": status, "lines": lines, "reasons": reasons,
            "counts": counts, "counts_line": counts_line, "arms": v, "exit": {"PASS": 0, "FAIL": 1, "INCOMPLETE": 3}[status]}


def report_md(rep: dict) -> str:
    out = ["# v24 memory part (report only; box/mem_report.py)", "", f"Results: `{rep['results']}`", "",
           f"**Memory: {rep['status']}**", ""] + [f"- {x}" for x in rep["lines"]] + [f"- {x}" for x in rep["reasons"]]
    if rep["counts_line"]:
        out += ["", f"- {rep['counts_line']}"]
    out += ["", "| arm | N | stranded MiB | SGLang number GiB | hook median s | inactive split P2e MiB | torch | alloc conf |",
            "|---|---|---|---|---|---|---|---|"]
    for a, v in rep["arms"].items():
        if v:
            isb = v["inactive_split_P2e"]
            out.append(f"| {a} | {v['N']} | {v['stranded'] / MiB:.1f} | {v['sglang'] / GiB:.3f} | {v['hook']:.3f} | "
                       f"{'' if not isinstance(isb, int) else f'{isb / MiB:.1f}'} | {v['torch']} | {v['alloc_conf']} |")
        else:
            out.append(f"| {a} | unusable | | | | | | |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = a.results.resolve()
    if not res.is_dir():
        print("usage: --results must be a directory", file=sys.stderr)
        return 2
    out = res / "60_memory" if a.write else a.out.resolve()
    if not a.write and (out == res or res in out.parents or (out.exists() and any(out.iterdir()))):
        print("usage: --out must be a new or empty directory outside the results", file=sys.stderr)
        return 2
    rep = report(res)
    out.mkdir(parents=True, exist_ok=True)
    (out / "memory_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    (out / "MEMORY.md").write_text(report_md(rep))
    print(f"M0E MEMORY (report only): {rep['status']}")
    for x in rep["lines"] + rep["reasons"] + ([rep["counts_line"]] if rep["counts_line"] else []):
        print("  " + x)
    return rep["exit"]


if __name__ == "__main__":
    sys.exit(main())
