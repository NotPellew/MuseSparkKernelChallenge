#!/usr/bin/env python3
"""compress.sat.cz2_lab: run the PINNED CUDA czk lab (pinned/lab_cz2.py = czk.cu modes 0-8 via NVRTC) on this GPU and
summarise it against the judge. MEASUREMENT ONLY (lossless 12-bit BF16 weight planes; nothing goes into a submission).

  python cz_lab.py [--only c2_exact,c2_main,c2_dthru,c2_near] [--budget 240] [--shapes pooler:1,qkv_gate:32]
                   [--out DIR] [--judge-log LOG ...] [--max-cands N]
  env CZ_SHAPES=pooler:1 overrides --shapes (handy for a short local smoke test through run_all).

Lab experiments (see pinned/lab_cz2.py): c2_exact = NVRTC build + bit-exact decode of 4 layers + all 65536 bf16 bit
patterns + GEMM error / probe-row exactness; c2_main = per (layer, m in 1/8/16/32): Triton incumbent (round-1 TUNED
table = submission.py) vs czk compressed (mode 1 register prefetch, 3 L2 hint, 5 cp.async ring, 7 two row tiles per
warp) and the same kernels on plain bf16 (0/4/6/8, the "kernel structure" control), winners re-timed; c2_dthru =
decode-only throughput (no MMA); c2_near = m 2/4/12/24 at the bucket's best compressed config.

Summary (stdout METRICS_JSON + DIR/cz_lab_summary.json): per shape d_best = inc - best compressed (us, > 0 = the
compressed kernel beats the Triton incumbent), margin_vs_best = d_best - (submission - cand_r2c judge time) (> 0 =
it would beat the best returned check, lsk-based 1.279x), what the 12-bit format buys at a fixed config
(plain - compressed), rental/judge ratios vs the judge's own run of the same lab (calibration), decode throughput.
Exit 3 if cuda.bindings (NVRTC) is missing (bare mode without cuda-python): recorded as skipped.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import czpins as CP  # noqa: E402

KV = re.compile(r"([A-Za-z@]+)=([-+]?[\d.]+|nan)(?:/(\S+))?(?: \[([^\]]+)\])?")
HEAD = re.compile(r"LAB c2_main (\w+) m(\d+) n(\d+) (.*)$")


class Tee:
    def __init__(self, real):
        self.real, self.buf = real, []

    def write(self, s):
        self.real.write(s)
        self.buf.append(s)
        return len(s)

    def flush(self):
        self.real.flush()


def parse_main(text: str) -> dict:
    """{(layer, m): {'pre': {k: (v, cfg)}, 'rr': {k: (v, cfg)}}} from 'LAB c2_main <layer> m<m> n<n> ... | rerun ...'."""
    out = {}
    for ln in text.splitlines():
        mt = HEAD.match(ln.strip())
        if not mt or " | rerun " not in ln:
            continue
        pre, rr = mt.group(4).split(" | rerun ", 1)

        def kv(s):
            d = {}
            for k, v, _span, cfg in KV.findall(s):
                try:
                    d[k] = (float(v), cfg or None)
                except ValueError:
                    pass
            return d
        out[(mt.group(1), int(mt.group(2)))] = dict(n=int(mt.group(3)), pre=kv(pre), rr=kv(rr))
    return out


def shape_summary(d: dict) -> dict:
    rr, pre = d["rr"], d["pre"]
    g = lambda k: rr[k][0] if k in rr and rr[k][0] == rr[k][0] else None  # noqa: E731 (nan -> None)
    inc = g("inc")
    comp = {"m1_regpf": g("comp"), "m3_hint": g("hint"), "m5_cpasync": g("ca"), "m7_rpw2": g("rpw")}
    comp = {k: v for k, v in comp.items() if v is not None}
    best_mode = min(comp, key=comp.get) if comp else None
    plain = {"m1_regpf": g("plain@c"), "m3_hint": g("plainhint"), "m5_cpasync": g("caplain"), "m7_rpw2": g("rpwplain")}
    fmt_gain = {k: round(plain[k] - comp[k], 3) for k in comp if plain.get(k) is not None}
    cfg = {"m1_regpf": pre.get("comp", (0, None))[1], "m5_cpasync": rr.get("ca", (0, None))[1],
           "m7_rpw2": rr.get("rpw", (0, None))[1]}
    return dict(inc=inc, comp=comp, best_mode=best_mode, best_comp=comp.get(best_mode),
                d_best=round(inc - comp[best_mode], 3) if best_mode and inc else None,
                plain_best=min([v for v in plain.values() if v is not None], default=None),
                fmt_gain_same_cfg=fmt_gain, triv=g("triv"), nopatch=g("nopatch"), cfg=cfg,
                decode_alu_us=round(g("comp") - g("triv"), 3) if g("comp") and g("triv") else None,
                patch_us=round(g("comp") - g("nopatch"), 3) if g("comp") and g("nopatch") else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", default="lab_cz2", help="pinned lab module name (pinned/<lab>.py); Sunday: lab_cz2_ctap")
    ap.add_argument("--only", default="c2_exact,c2_main,c2_dthru,c2_near")
    ap.add_argument("--budget", type=float, default=240)
    ap.add_argument("--shapes", default=None, help="layer:m,... (default: the 16 scored m<=32 BF16 shapes)")
    ap.add_argument("--max-cands", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--judge-log", action="append", default=None,
                    help=f"judge log(s) of the same lab for calibration (default {CP.CZ2_JUDGE_LOG} + any "
                         "dev/compress/profiles/cz_check[34].*.log that has returned)")
    a = ap.parse_args()
    out_dir = a.out or os.environ.get("OKC_EXP_OUT") or "/tmp/cz_lab"
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(os.path.join(CP.PINNED, a.lab + ".py")):
        print(f"NEEDS_CODE pinned/{a.lab}.py is not built yet (see h200/notes/compress.md)")
        print("METRIC status=needs_code")
        sys.exit(3)
    pins_ok = CP.check_pins([a.lab + ".py", "labutil.py", "lab.py"])
    if not CP.have_cuda_bindings():
        print("cz_lab: cuda.bindings (nvrtc) not importable here: the czk lab cannot build (bare mode?)")
        print("METRIC status=no_cuda_bindings")
        sys.exit(3)
    import torch

    L = CP.load_pinned(a.lab + ".py", a.lab)
    lab = CP.load_pinned("lab.py", "lab")
    props = torch.cuda.get_device_properties(0)
    big_smem = props.shared_memory_per_block_optin >= 200 * 1024
    L.OPT["max_stages"] = 8 if big_smem else 2  # the Triton incumbent's num_stages=4 needs > 101 KB smem
    shapes = os.environ.get("CZ_SHAPES") or a.shapes
    if shapes:
        L.OPT["shapes"] = [(s.split(":")[0], int(s.split(":")[1])) for s in shapes.split(",") if s]
    if a.max_cands:
        L.OPT["max_cands"] = a.max_cands
    print(f"cz_lab: gpu={props.name} sms={props.multi_processor_count} smem_optin={props.shared_memory_per_block_optin}"
          f" max_stages={L.OPT['max_stages']} shapes={L.OPT['shapes'] or 'all 16'} only={a.only}", flush=True)
    t0 = time.time()
    tee = Tee(sys.stdout)
    with contextlib.redirect_stdout(tee):
        lab.run([L], a.budget, 400000, a.only, allow_risky=True)
    text = "".join(tee.buf)
    open(os.path.join(out_dir, "cz_lab.log"), "w").write(text)
    wall = time.time() - t0

    # ------------------------------------------------------------------------------------------- summary
    S = dict(wall_s=round(wall, 1), pins_ok=pins_ok, gpu=props.name)
    ex = [ln for ln in text.splitlines() if ln.startswith("LAB c2_exact")]
    if ex:
        dec = re.findall(r"decode_exact=(\w+)", "\n".join(ex))
        adv = re.findall(r"exact=(\w+)", "\n".join(ln for ln in ex if "adversarial" in ln))
        probes = re.findall(r"probe=(\w+)/(\w+)", "\n".join(ex))
        errs = [float(v) for v in re.findall(r" e1=([\d.e+-]+)", "\n".join(ex))]
        S["exact_layers"] = dec
        S["exact_all"] = bool(dec) and all(v == "True" for v in dec + adv) and all(
            p == ("True", "True") for p in probes)
        S["gemm_relerr_max"] = max(errs) if errs else None
        S["exact_errors"] = [ln for ln in ex if " ERR " in ln][:3]
    main_d = parse_main(text)
    per = {f"{l}:{m}": shape_summary(d) for (l, m), d in sorted(main_d.items())}
    try:
        sub = CP.per_layer_m(CP.judge_shapes(CP.SUB_PROFILE))
        best = CP.per_layer_m(CP.judge_shapes(CP.BEST_PROFILE))
    except Exception as e:  # noqa: BLE001
        sub, best = {}, {}
        print(f"cz_lab: judge profiles unreadable ({e}); margin_vs_best not computed")
    for key, s in per.items():
        l, m = key.split(":")
        jk = (l, int(m))
        if s.get("d_best") is not None and jk in sub and jk in best:
            s["best_gain_judge"] = round(sub[jk] - best[jk], 3)  # how much cand_r2c beats the Triton board file
            s["margin_vs_best"] = round(s["d_best"] - s["best_gain_judge"], 3)
    S["shapes"] = per
    S["n_shapes"] = len(per)
    dvals = {k: v["d_best"] for k, v in per.items() if v.get("d_best") is not None}
    mvals = {k: v["margin_vs_best"] for k, v in per.items() if v.get("margin_vs_best") is not None}
    S["wins_vs_triton"] = sorted(k for k, v in dvals.items() if v > 0)
    S["wins_vs_best"] = sorted(k for k, v in mvals.items() if v >= 0.3)
    if mvals:
        kb = max(mvals, key=mvals.get)
        S["best_margin_us"], S["best_margin_shape"] = mvals[kb], kb
    modes = [v["best_mode"] for v in per.values() if v.get("best_mode")]
    S["best_mode_counts"] = {md: modes.count(md) for md in sorted(set(modes))}
    fg = [g for v in per.values() for g in v["fmt_gain_same_cfg"].values()]
    S["fmt_gain_same_cfg_med"] = round(statistics.median(fg), 3) if fg else None
    S["plain_struct_gap_med"] = (round(statistics.median([v["plain_best"] - v["inc"] for v in per.values()
                                                          if v.get("plain_best") and v.get("inc")]), 3)
                                 if per else None)
    dt = [ln for ln in text.splitlines() if ln.startswith("LAB c2_dthru grid=")]
    if dt:
        def mx(tag):
            v = [float(x) for ln in dt for x in re.findall(tag + r":cold=[\d.]+us\(\d+GW/s,(\d+)GB/s\)", ln)]
            return max(v) / 1e3 if v else None
        S["dthru_raw_tbps"], S["dthru_dec_tbps"], S["dthru_triv_tbps"] = mx("raw"), mx("dec"), mx("triv")
    # calibration vs the judge's own run of this lab (same synthetic weights / configs / timing code)
    logs = a.judge_log
    if logs is None:
        import glob
        logs = [CP.CZ2_JUDGE_LOG] + sorted(glob.glob(os.path.join(CP.REPO, "dev/compress/profiles/cz_check[34].*.log")))
    cal = {}
    for lp in logs:
        p = lp if os.path.isabs(lp) else os.path.join(CP.REPO, lp)
        if not os.path.exists(p):
            continue
        jd = parse_main(open(p, errors="replace").read())
        for k, d in jd.items():
            key = f"{k[0]}:{k[1]}"
            if key not in per:
                continue
            for fld in ("inc", "comp", "plain@c"):
                if fld in d["rr"] and fld in main_d[k]["rr"]:
                    cal.setdefault(fld, []).append(main_d[k]["rr"][fld][0] / d["rr"][fld][0])
        S.setdefault("judge_logs", []).append(os.path.relpath(p, CP.REPO))
    for fld, v in cal.items():
        S[f"calib_{fld.replace('@', '_')}_ratio_med"] = round(statistics.median(v), 4)
        S[f"calib_{fld.replace('@', '_')}_n"] = len(v)
    # ------------------------------------------------------------------------------------------- verdicts
    verdict = []
    if "exact_all" in S:
        verdict.append("EXACT ok (bit-exact decode + probe rows on this GPU)" if S["exact_all"] else
                       "EXACT FAILED -> stop all compression work until the format bug is found")
    if per:
        if S["wins_vs_best"]:
            verdict.append(f"CZK beats the best returned check by >= 0.3 us at {S['wins_vs_best']} -> Sunday: "
                           "fold that mode into a bf16 candidate for those shapes (needs_code)")
        else:
            verdict.append("CZK structure dead vs lsk (no shape >= 0.3 us better than cand_r2c): compression only "
                           "via lsk-cz (gated on sat.lsk_bytes)")
    cr = S.get("calib_inc_ratio_med")
    if cr:
        verdict.append(f"CALIB rental/judge inc ratio {cr:.3f} -> " +
                       ("absolute lab times comparable" if 0.97 <= cr <= 1.03 else
                        "rental biased: read only in-run deltas"))
    S["verdict"] = verdict
    for v in verdict:
        print("DECISION " + v)
    json.dump(S, open(os.path.join(out_dir, "cz_lab_summary.json"), "w"), indent=1, default=str)
    flat = {k: v for k, v in S.items() if k not in ("shapes",)}
    flat["d_best"] = {k: v.get("d_best") for k, v in per.items()}
    flat["margin_vs_best"] = {k: v.get("margin_vs_best") for k, v in per.items()}
    print("METRICS_JSON " + json.dumps(flat, default=str))
    print(f"cz_lab: wrote {out_dir}/cz_lab_summary.json ({wall:.0f}s)")
    if ("c2_main" in a.only.split(",") and not per) or ("exact_all" in S and not S["exact_all"]):
        sys.exit(1)  # the lab ran but produced no timing rows / the bit-exact check failed


if __name__ == "__main__":
    main()
