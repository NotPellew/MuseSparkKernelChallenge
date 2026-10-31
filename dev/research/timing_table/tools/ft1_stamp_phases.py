#!/usr/bin/env python3
"""FT-1 P1s stamps -> per-kernel PHASE rows in build_table's `tt-phases-v1` format (gap B4).  CPU only.

  .venv-judge/bin/python dev/research/timing_table/tools/ft1_stamp_phases.py --res h200/results/ft1 [--out DIR]
  (numpy is needed for the decode npz files: ft1_stamps.decode_npz imports it; the system python3 has none)

Reads, with FT-1's OWN parser h200/spec/ft1/ft1_stamps.py (unchanged):
  decode   <res>/decode/p1/stamps_s10/stamps_T*.npz   (stack10 stamp copy via stamp_drv.py), else stamps_s9/ (labelled PROXY)
           tags T1 / T8 / T16 = scored shapes d1s / v1s / d16s (ft1_common.STAMP_SHAPES_DECODE)
  moe      <res>/moe/p1/stp_*.json                    (round2/stp_run.py: V1s = c1b + write-only stamps, V1n = c1b, V3 = stream)

Writes <out>/<decode|moe>/phases_stamps.json (`phases_json` input kind; one entry per shape x kernel) and stamp_phases.md:

  decode, per stamped kernel (qkv, o, pooler(+router), unpooler, experts -> role moe):
     "PDL wait"  = median over CTAs (wait returned - entry)                     floor 0 (waiting for the predecessor: time moved)
     "work"      = last CTA end - median wait return (the tail is part of it)   floor = the kernel floor (whole)
  decode `kernel_clean_us` (-> the table's residual row = clean - stamped window) = the P2 node duration of the cand side's ONE kernel of that role
     in that shape (<out>/decode/cand/kernels_n.csv, written by ft1_phase_split.py: run it first); `kernel_pos` = its replay position.
  moe, the 8-step chain of ft1_stamps.MOE_CHAIN (telescopes to exit_max); phase A carries 2/3 of the byte/FLOP floor (w13), phase B 1/3 (w2)
     -- the same convention as tt/readers/stamps.py C1B_PHASES.

RULE 8 (FT-1 README): a per-kernel stamp row counts only if |stamp A/A| <= 1 % of the shape's total.
  decode: A/A = t_stamp - t_nostamp (median of the stamped vs the unstamped graph in the same process), total = t_nostamp.
  moe:    A/A = paired median V1s - V1n, total = V1n.
A shape that fails is written with method `stamps_aa_fail`: the table shows its us and NO gain.  These are the ONLY phase rows that may
carry a per-phase time-to-gain; the shares of ft1_phase_split.py never do.
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
REPO = PKG.parents[2]
SPEC = REPO / "h200" / "spec"
for _p in (SPEC / "ft1", PKG):
    sys.path.insert(0, str(_p))

import ft1_common as C          # noqa: E402
import ft1_stamps as ST         # noqa: E402
from tt import roles            # noqa: E402
from tt.readers import ft       # noqa: E402

AA_LIMIT_PCT = 1.0
DECODE_ROLE = {"qkv": "qkv", "o": "o", "pooler+router": "pooler", "unpooler": "unpooler", "experts": "moe"}
DECODE_ORDER = ["qkv", "o", "pooler+router", "experts", "unpooler"]
MOE_FLOOR = {"phase A": 2 / 3, "phase B": 1 / 3}
PASS = "FT-1 P1s in-graph %globaltimer stamps"


def p2_kernel_clean(shapes, problem, case, role, warnings, tag):
    """The clean (unstamped) node duration of the ONE kernel of `role` in the shape `case` of the FT-1 P2 split of the cand side
    (`shapes` = ft.read_nsys of <phase_split>/decode/cand, the files the table reads as ft_nsys), and its replay position.
    FT-1 P1 (time_main.json) holds only whole-graph event times, no per-kernel time; the per-kernel clean time is the P2 node duration
    (the same `dur_us` the ncu-share rows use as `kernel_clean_us`).  -> (dur_us | None, pos | None); None when the shape or a unique
    kernel of the role is missing (warning added)."""
    sh = next((s for s in shapes.values() if s["case"] == case and s["kernels"]), None)
    if sh is None:
        warnings.append(f"decode {tag}: no P2 shape matches the case: kernel_clean_us left null")
        return None, None
    hit = [k for k in sh["kernels"] if roles.role_of(k.name, problem)[0] == role]
    if len(hit) != 1:
        warnings.append(f"decode {tag}: {len(hit)} P2 kernels with role {role} (need exactly 1): kernel_clean_us left null")
        return None, None
    return hit[0].dur_us, hit[0].pos


def decode_phases(res: Path, candidate, warnings, p2_dir=None):
    """-> (tt-phases-v1 dict | None, summary rows).  `p2_dir` = the FT-1 P2 split of the cand side (default <res>/phase_split/decode/cand)"""
    if p2_dir is None:
        p2_dir = res / "phase_split" / "decode" / "cand"
    p1 = res / "decode" / "p1"
    p2 = ft.read_nsys(p2_dir, "decode_layer") if (Path(p2_dir) / "kernels_n.csv").exists() else {}
    if not p2:
        warnings.append(f"decode: no P2 split of the cand side in {p2_dir}: kernel_clean_us stays null (no residual rows)")
    src = next((n for n in ("stamps_s10", "stamps_s9") if (p1 / n).is_dir() and list((p1 / n).glob("stamps_T*.npz"))), None)
    if src is None:
        return None, []
    if src == "stamps_s9":
        warnings.append("decode: stamps_s10 is missing; the s9 stamp copy is used and labelled PROXY (not the stack10 build)")
        candidate = "PROXY: s9 stamp copy (NOT the stack10 build)"
    data = ST.decode_dir(p1 / src)
    tcs = ft.task_cases(REPO, "decode_layer")
    clean = {}
    if (p1 / "time_main.json").exists():
        try:
            clean = {i: r["clean_us"] for i, r in ft.read_ft1_p1(p1 / "time_main.json", "decode_layer", REPO, "cand").items()}
        except (KeyError, ValueError) as e:
            warnings.append(f"decode: P1 cand clean times not read ({e})")
    shapes, rows = [], []
    for tag, idx in C.STAMP_SHAPES_DECODE.items():
        d = data.get(tag)
        if d is None:
            warnings.append(f"decode: no stamps_{tag}.npz in {src}")
            continue
        tc = tcs[idx]
        aa_us = d["t_stamp_us"] - d["t_nostamp_us"]
        aa_pct = 100 * aa_us / d["t_nostamp_us"]
        ok = abs(aa_pct) <= AA_LIMIT_PCT
        method = "stamps" if ok else "stamps_aa_fail"
        rows.append(dict(problem="decode", shape=tag, idx=idx, source=src, t_nostamp_us=d["t_nostamp_us"], t_stamp_us=d["t_stamp_us"],
                         aa_us=aa_us, aa_pct=aa_pct, counts=ok, reps=d["reps"], p1_clean_cand_us=clean.get(idx)))
        tail_note = ""
        for kname in DECODE_ORDER:
            k = d["kernels"].get(kname)
            if not k or k.get("wait") is None or k.get("work") is None:
                continue
            common = (f"{src} {tag}: median over {d['reps']} stamped replays, {int(k['ncta'])} CTAs; stamp A/A {aa_us:+.3f} us "
                      f"({aa_pct:+.2f} % of the unstamped {d['t_nostamp_us']:.2f} us)"
                      + ("" if ok else f" > {AA_LIMIT_PCT:g} %: NOT COUNTED (rule 8)")
                      + ("; PROXY (s9 stamp copy, not the stack10 build)" if src == "stamps_s9" else ""))
            phases = [
                dict(phase="PDL wait (median CTA: entry -> griddepcontrol.wait returned)", us=k["wait"], method=method,
                     floor_frac=None, note=f"{common}; waiting for the predecessor: time moved, not removable on its own"),
                dict(phase="work (median wait return -> last CTA end)", us=k["work"], method=method,
                     floor_frac={"bytes": 1.0, "flops": 1.0},
                     note=f"{common}; includes the tail (median CTA end -> last CTA end) {k['tail']:.3f} us; floor = the whole kernel floor"),
            ]
            kclean, kpos = p2_kernel_clean(p2, "decode_layer", tc["case"], DECODE_ROLE[kname], warnings, f"{tag}/{kname}") if p2 else (None, None)
            e = dict(case=tc["case"], kernel_role=DECODE_ROLE[kname], kernel_clean_us=kclean, phases=phases)
            if kpos is not None:
                e["kernel_pos"] = kpos
            shapes.append(e)
    source = str(p1 / src) + (f" ; {Path(p2_dir) / 'kernels_n.csv'} (kernel_clean_us = P2 node duration of the cand side)" if p2 else "")
    return dict(format="tt-phases-v1", candidate=candidate, problem="decode_layer", source=source, pass_=PASS, shapes=shapes), rows


def moe_phases(res: Path, candidate, warnings):
    p1 = res / "moe" / "p1"
    files = sorted(p1.glob("stp_*.json")) if p1.is_dir() else []
    if not files:
        return None, []
    data = ST.moe_stp(files)
    tcs = ft.task_cases(REPO, "moe_w4a16")
    shapes, rows = [], []
    for bs, d in sorted(data.items()):
        tc = next((t for t in tcs if t["case"].get("bs") == bs), None)
        if tc is None:
            warnings.append(f"moe: stamps for bs {bs} but TASK.md has no scored shape with that bs: skipped")
            continue
        aa_us, v1n = d["aa_V1s_minus_V1n_us"], d["V1n_us"]
        aa_pct = 100 * aa_us / v1n
        ok = abs(aa_pct) <= AA_LIMIT_PCT
        method = "stamps" if ok else "stamps_aa_fail"
        rows.append(dict(problem="moe", shape=f"bs{bs}", idx=tcs.index(tc), source="stp_*.json", t_nostamp_us=v1n, t_stamp_us=d["V1s_us"],
                         aa_us=aa_us, aa_pct=aa_pct, counts=ok, reps=None, procs=d["procs"], p1_clean_cand_us=None))
        common = (f"{d['procs']} process(es), median of the process values; stamped arm V1s - clean V1n = {aa_us:+.3f} us "
                  f"({aa_pct:+.2f} % of V1n {v1n:.2f} us)" + ("" if ok else f" > {AA_LIMIT_PCT:g} %: NOT COUNTED (rule 8)"))
        phases = []
        for lab, v in d["chain"]:
            if v is None:
                continue
            fr = next((f for pre, f in MOE_FLOOR.items() if lab.startswith(pre)), None)
            phases.append(dict(phase=lab, us=v, method=method, floor_frac=None if fr is None else {"bytes": fr, "flops": fr}, note=common))
        shapes.append(dict(case=tc["case"], kernel_role="moe", kernel_clean_us=v1n, phases=phases))
    return dict(format="tt-phases-v1", candidate=candidate, problem="moe_w4a16", source=str(p1), pass_=PASS, shapes=shapes), rows


def _dump(doc, path: Path):
    doc = dict(doc)
    doc["pass"] = doc.pop("pass_")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1))


def summary_md(rows, warnings):
    L = ["# FT-1 stamp phases (rule 8: a stamp row counts only if |A/A| <= 1 % of the shape total)", "",
         "| problem | shape | source | unstamped us | stamped us | A/A us | A/A % | counts | P1 cand clean us |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['problem']} | {r['shape']} | {r['source']} | {r['t_nostamp_us']:.3f} | {r['t_stamp_us']:.3f} | {r['aa_us']:+.3f} | "
                 f"{r['aa_pct']:+.2f} | {'yes' if r['counts'] else 'NO (shown, no gain)'} | "
                 f"{'' if r.get('p1_clean_cand_us') is None else '%.3f' % r['p1_clean_cand_us']} |")
    L += ["", "## Warnings", ""] + ([f"- {w}" for w in warnings] or ["- none"])
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--res", default=str(C.RESULTS))
    ap.add_argument("--out", default=None, help="default: <res>/phase_split")
    ap.add_argument("--decode-candidate", default="stack10 (stamp copy cand_s10_stamp.py)")
    ap.add_argument("--moe-candidate", default="c1b (V1s stamped arm)")
    a = ap.parse_args(argv)
    res = Path(a.res)
    out = Path(a.out) if a.out else res / "phase_split"
    warnings, rows, rc = [], [], 0
    for name, fn, cand in (("decode", decode_phases, a.decode_candidate), ("moe", moe_phases, a.moe_candidate)):
        doc, rs = fn(res, cand, warnings, **({"p2_dir": out / "decode" / "cand"} if name == "decode" else {}))
        if doc is None:
            print(f"STAMPS MISSING: {name} (no stamp files under {res / name / 'p1'})")
            rc = max(rc, 2)
            continue
        _dump(doc, out / name / "phases_stamps.json")
        rows += rs
        print(f"{name}: {len(doc['shapes'])} kernel entries, {sum(1 for r in rs if r['counts'])}/{len(rs)} shapes pass rule 8 -> {out / name / 'phases_stamps.json'}")
    (out / "stamp_phases.md").parent.mkdir(parents=True, exist_ok=True)
    (out / "stamp_phases.md").write_text(summary_md(rows, warnings))
    for w in warnings:
        print("WARN", w)
    return rc


if __name__ == "__main__":
    sys.exit(main())
