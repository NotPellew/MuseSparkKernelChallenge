#!/usr/bin/env python3
"""K-08 -- cp.async ring depth (smem pipeline stages) sweep on a patched COPY of vjeux's attention kernel.

Measurements only; the lab copy is never submitted and nothing outside it changes.

The published file's ring depth is a compile-time constant per config (`Cfg::STAGES`: 3 for the per-request
kernels and the q_len-1 flat kernel, 4 for the q_len-8 flat kernel, 6/8 for the two-stream S2/F2 kernels). The
lab copy adds `OKC_ST_FORCE`, which overrides the *single-stream* depths only (S2/F2 keep their published 6/8: their
prologue index arithmetic is shaped for those depths, so perturbing them is a separate, riskier experiment).

Per stage value this builds the lab file, captures one CUDA graph per scored shape, checks numerics through the
problem's own reference, and times it **interleaved** against a control built in the same process. The control is
`OKC_ST_FORCE=0`, i.e. the published per-config constants (q_len-1: 3, q_len-8 flat: 4), so every ratio is
"forced depth vs published" for that very config; `--stages 0` repeats that build and is the A/A noise floor.
Judge-shaped timing: 300 us gate + 256 MB cold-L2 read flush before every replay, event median, net of overhead.

Legality: only the ring depth changes; the kernel still reads each weight/KV byte once inside the timed call, no
cross-call state, no L2 persistence, FP32 accumulators and FP8/FP16 operands as published.

usage (repo root, okc_dev):  python3 h200/spec/k-ring/ring_sweep.py --out h200/results/spec/k-ring
Local: sm_90a-only code -> compile-check only (h200/spec/k-ring/compile_sm90_lab.py).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "h200"))

LAB = Path(__file__).resolve().parent / "vj_attn_stage_lab.py"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "h200/results/spec/k-ring"))
    ap.add_argument("--stages", default="0,3,2,4,5",
                    help="0 = A/A (a second capture of the published build), then the depths to test")
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--shapes", default="", help="comma-separated scored-shape indices (default: all)")
    ap.add_argument("--budget-s", type=float, default=1000.0)
    args = ap.parse_args(argv)

    import torch
    import replica_core as rc

    t_start = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stages = [int(x) for x in args.stages.split(",") if x.strip() != ""]

    prob = rc.Problem("attention")
    weights = prob.make_weights(prob.scored()) if prob.has_weights else None
    torch.cuda.synchronize()
    cases = prob.scored()
    pick = [int(x) for x in args.shapes.split(",")] if args.shapes else list(range(len(cases)))
    print(f"[k-ring] {prob.name} gpu={torch.cuda.get_device_name(0)} shapes={pick} stages={stages}", flush=True)

    sandbox = rc.sandbox_dir("okc_spec_kring_")
    mod = rc.load_module(LAB, "k_ring_lab", sandbox)
    keep = []          # every built extension stays referenced: a replayed graph points at its cubin

    def build(stage: int, tag: str = ""):
        # stage != 0: `_build` already suffixes the extension name with `_st<stage>`, so pass no tag (a tag here
        # produced `_st3_st3`). stage == 0 needs an explicit tag so the control and the A/A rebuild are distinct.
        ext = mod._build(tag=tag, stage=stage)
        keep.append(ext)
        return ext

    timer = rc.Timer(flush_mb=256, gate_us=300.0, order="gate_flush", kind="read")
    ov = timer.overhead(30)["overhead_ns"]

    def capture_shape(mod_inst, case, i):
        d0 = prob.make_input(case, rc.stable_seed(rc.case_label(case)), weights)
        so = rc.clone_data(d0)
        g, out_o = rc.capture(lambda: mod_inst.kernel_fn(so))
        g.replay()
        torch.cuda.synchronize()
        ok, msg = prob.check(d0, out_o, so, weights)
        return d0, so, g, out_o, bool(ok), str(msg)[:300]

    # ---- control: stage 0 = the published per-config ring depths, untouched ------------------------------------
    t0 = time.time()
    mod._MOD = build(0, "_ctrl")
    build_s = {0: round(time.time() - t0, 1)}
    ctrl = {}
    for i in pick:
        d0, so, g, out_o, ok, msg = capture_shape(mod, cases[i], i)
        ctrl[i] = {"g": g, "so": so, "d0": d0, "out": out_o, "ok": ok, "msg": msg}
        print(f"[k-ring] control s{i}: check {'ok' if ok else 'FAILED ' + msg}", flush=True)
    ctrl_us = {i: (statistics.median([timer.time_graph(ctrl[i]["g"]) for _ in range(args.reps)]) - ov) / 1e3
               for i in pick}
    for i in pick:
        print(f"[k-ring] control s{i}: {ctrl_us[i]:8.2f} us", flush=True)

    # ---- A/A: a second, separately built and separately captured instance of the published kernel -------------
    t0 = time.time()
    mod._MOD = build(0, "_aa")
    aa_build_s = round(time.time() - t0, 1)
    aa = {}
    for i in pick:
        d0, so, g, out_o, ok, msg = capture_shape(mod, cases[i], i)
        aa[i] = {"g": g, "so": so, "d0": d0, "out": out_o, "ok": ok, "msg": msg}
    print(f"[k-ring] A/A: separately built stage-0 instance ({aa_build_s}s), {len(aa)} graphs", flush=True)

    results = {"experiment": "k-ring", "what": "cp.async ring depth sweep on vjeux attention (patched copy)",
               "file": str(LAB.relative_to(REPO)),
               "file_sha256": rc.file_sha256(LAB),
               "gpu": {"name": torch.cuda.get_device_name(0), "sms": torch.cuda.get_device_properties(0).multi_processor_count,
                       "torch": torch.__version__},
               "timer": {"flush_mb": 256, "gate_us": 300.0, "order": "gate_flush", "overhead_ns": ov},
               "reps": args.reps, "control_stage": 0, "stages": stages,
               "control_us": {str(i): round(ctrl_us[i], 3) for i in pick},
               "control_build_s": build_s[0], "aa_build_s": aa_build_s, "shapes": [],
               "build_s": {"0": build_s[0], "0aa": aa_build_s}, "aa": None}
    (out / "ring_sweep.json").write_text(json.dumps(results, indent=1))

    for stage in stages:
        if stage == 0:
            var = aa            # A/A: a separately built and captured instance of the same (published) kernel
        else:
            if time.time() - t_start > args.budget_s:
                print(f"[k-ring] budget reached before stage {stage}", flush=True)
                break
            t0 = time.time()
            mod._MOD = build(stage)   # _build suffixes the name with _st<stage> itself
            results["build_s"][str(stage)] = round(time.time() - t0, 1)
            var = {}
            for i in pick:
                d0, so, g, out_o, ok, msg = capture_shape(mod, cases[i], i)
                var[i] = {"g": g, "so": so, "d0": d0, "out": out_o, "ok": ok, "msg": msg}
                if not ok:
                    print(f"[k-ring] stage {stage} s{i}: NUMERICS FAILED {msg}", flush=True)

        rows = []
        for i in pick:
            runs_c, runs_v = [], []
            for j in range(args.reps):
                # alternate ctrl/var order: any thermal or clock drift then hits both arms equally, and the two
                # replays of a rep are adjacent in time, so their ratio is a paired measurement.
                if j % 2 == 0:
                    c_ns = timer.time_graph(ctrl[i]["g"])
                    v_ns = timer.time_graph(var[i]["g"])
                else:
                    v_ns = timer.time_graph(var[i]["g"])
                    c_ns = timer.time_graph(ctrl[i]["g"])
                runs_c.append(c_ns)
                runs_v.append(v_ns)
            uc = (statistics.median(runs_c) - ov) / 1e3
            uv = (statistics.median(runs_v) - ov) / 1e3
            paired = statistics.median([v / c for c, v in zip(runs_c, runs_v)])
            rows.append({"index": i, "label": rc.case_label(cases[i]), "ctrl_us": round(uc, 3),
                         "var_us": round(uv, 3), "ratio": round(uv / uc, 4),
                         "paired_ratio": round(paired, 4), "check_ok": var[i]["ok"]})
            print(f"[k-ring] stage {stage} s{i}: ctrl {uc:8.2f} var {uv:8.2f} ratio {uv / uc:.4f} "
                  f"paired {paired:.4f}" + ("" if var[i]["ok"] else "  CHECK FAILED"), flush=True)

        # per-family geomeans: the published depth differs by family (q_len-1: 3, q_len-8 flat: 4), so a stage
        # that is "shallower" on one family can be the published value on another.
        def gm_of(sel):
            xs = [r["paired_ratio"] for r in rows if sel(r["label"])]
            return round(math.exp(sum(math.log(x) for x in xs) / len(xs)), 4) if xs else None
        fam = {"q_len=1": gm_of(lambda lb: "q_len=8" not in lb),
               "q_len=8": gm_of(lambda lb: "q_len=8" in lb),
               "all": gm_of(lambda lb: True)}
        results["shapes"].append({"stage": stage, "rows": rows, "geomean_ratio": fam,
                                  "all_checks_ok": all(r["check_ok"] for r in rows)})
        print(f"[k-ring] stage {stage}: geomean paired ratio {fam}", flush=True)
        if stage == 0:
            results["aa"] = {"rows": rows, "geomean_ratio": fam,
                             "all_checks_ok": all(r["check_ok"] for r in rows)}
        (out / "ring_sweep.json").write_text(json.dumps(results, indent=1))

    results["total_s"] = round(time.time() - t_start, 1)
    (out / "ring_sweep.json").write_text(json.dumps(results, indent=1))
    (out / "ring_sweep.md").write_text(md(results))
    print(f"[k-ring] wrote {out}/ring_sweep.json/.md in {results['total_s']:.0f}s", flush=True)
    return 0


def md(doc: dict) -> str:
    g = doc["gpu"]
    L = ["# K-08 - cp.async ring depth sweep on vjeux attention (patched lab copy)", "",
         f"{g['name']} ({g['sms']} SMs, torch {g['torch']}) · file `{doc['file']}` sha256 `{doc['file_sha256'][:12]}` · "
         f"{doc['reps']} interleaved replays/shape · 256 MB flush + 300 us gate · net of replay overhead", "",
         f"Control = stage {doc['control_stage']} = the published per-config ring depth (no override). Stage 0 in "
         "`--stages` is a **second, separately built and captured instance** of that same kernel: its ratio is the "
         "A/A noise floor (build-to-build plus replay noise), not just a repeat of the same graph. Ratios are paired "
         "(each rep times ctrl and var back to back, order alternating) and the per-shape number is the median of "
         "the per-rep ratios. Ratios > 1 mean the forced depth is slower. The published depth is 3 on the q_len-1 "
         "kernels and 4 on the q_len-8 flat kernel, so stage 3 is a reduction on the latter and stage 4 is a no-op "
         "there.", ""]
    for blk in doc["shapes"]:
        gmr = blk["geomean_ratio"]
        L.append(f"## stage {blk['stage']} (build {doc['build_s'].get(str(blk['stage']), '-')} s) — geomean ratio "
                 f"{gmr.get('all')} (q_len=1: {gmr.get('q_len=1')}, q_len=8: {gmr.get('q_len=8')})")
        L.append("")
        L.append("| # | shape | control us | stage us | ratio (of medians) | ratio (paired median) | check |")
        L.append("|---|---|---|---|---|---|---|")
        for r in blk["rows"]:
            L.append(f"| {r['index']} | {r['label']} | {r['ctrl_us']:.2f} | {r['var_us']:.2f} | {r['ratio']:.4f} | "
                     f"{r['paired_ratio']:.4f} | {'ok' if r['check_ok'] else '**FAILED**'} |")
        L.append("")
    L.append("Reading: adopting a depth needs ratio ≤ 0.99 on its own shape family with the same A/A width "
             "(attention threshold is 2% at the judge, so a lab win under ~1% is not actionable). Compare within a "
             "family only: the published depth differs between the q_len-1 kernels (3) and the q_len-8 flat kernel "
             "(4), and the two-stream S2/F2 configs are off by default, so every shape is single-stream here.")
    L.append("")
    L.append(f"Total {doc['total_s']:.0f}s.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
