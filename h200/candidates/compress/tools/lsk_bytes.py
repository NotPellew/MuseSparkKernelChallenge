#!/usr/bin/env python3
"""compress.sat.lsk_bytes: how much of the bf16 best kernel's time (lsk = register-direct mma.sync fragments, the
kernel of check b157635c 1.279x / cand_r2g) scales with the weight bytes -- i.e. the upper bound of what lossless
12-bit planes (75% of the bytes, decode measured free on the judge H200) could save if they were streamed by lsk's
structure ("lsk-cz", not built yet). MEASUREMENT ONLY.

  python lsk_bytes.py [--shapes pooler:1,...] [--fracs 1,0.75,0.5] [--rounds 3] [--reps 30] [--allowance-us 0.5]
                      [--out DIR] [--base-profile dev/r2/profiles/cand_r2c.b157635cb08b4108.json]

Per (layer, m) with an lsk entry in the pinned cand_r2g LSK_TABLE, the same lsk config is timed judge-like (CUDA graph,
512 MB read flush before every replay, event time, pinned labutil) on random weights of 100 / 75 / 50 % of the bytes:
  proxy 'k' = same grid, K cut to 75 % (only where every warp's 64-wide chunk count stays an integer), else
  proxy 'n' = same per-CTA work, N cut to 75 % (fewer CTAs).
saving25 = t(100 %) - t(75 %) scaled to exactly 25 % of the bytes; the projection subtracts max(0, saving25 -
allowance) (allowance = exception patch + decode ALU, czk on the judge: +0.1..0.5 us) from cand_r2c's judge times
and recomputes the okc problem speedup (load-weighted, geo-mean over loads).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import czpins as CP  # noqa: E402

LAYERS = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096),
          "router": (256, 8192)}
DEFAULT_SHAPES = ("pooler:1,pooler:8,pooler:16,pooler:32,qkv_gate:1,qkv_gate:8,qkv_gate:16,unpooler:1,unpooler:8,"
                  "o:1,router:1,router:8,router:16")
WK = 8  # lsk warps per CTA (K split inside the CTA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default=DEFAULT_SHAPES)
    ap.add_argument("--fracs", default="1,0.75,0.5")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--allowance-us", type=float, default=0.5)
    ap.add_argument("--base-profile", default=CP.BEST_PROFILE)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out_dir = a.out or os.environ.get("OKC_EXP_OUT") or "/tmp/lsk_bytes"
    os.makedirs(out_dir, exist_ok=True)
    pins_ok = CP.check_pins(["cand_r2g.py", "labutil.py"])
    import torch

    LU = CP.load_pinned("labutil.py", "labutil")
    t0 = time.time()
    R = CP.load_pinned("cand_r2g.py", "cand_r2g_pinned")
    if R._lsk_build() is None:
        print(f"lsk_bytes: lsk build failed: {R._LSK_ERR}")
        print("METRIC status=lsk_build_failed")
        sys.exit(3 if "nvcc" in R._LSK_ERR.lower() or "ninja" in R._LSK_ERR.lower() else 1)
    t_build = time.time() - t0
    dev = "cuda"
    fracs = [float(f) for f in a.fracs.split(",")]
    assert fracs[0] == 1.0, "first fraction must be 1"
    gen = torch.Generator(device=dev).manual_seed(4242)
    rows = []  # (key, frac, proxy, byte_frac, fn)
    keep = []
    for sh in a.shapes.split(","):
        layer, m = sh.split(":")[0], int(sh.split(":")[1])
        bucket = next(b for b in R.M_BUCKETS if m <= b)
        ent = R.LSK_TABLE.get((layer, bucket))
        if not ent or ent[0] != "lsk":
            print(f"lsk_bytes: {layer} m{m}: no lsk entry in LSK_TABLE, skipped")
            continue
        cfg = ent[1]
        var, s = cfg[0], cfg[1]
        nb, rbw, d, hilo = R.LSK_VARS[var]
        n_full, k_full = LAYERS[layer]
        if layer == "unpooler" and m <= 8:
            n_full = 1024
        nch = k_full // 64
        for f in fracs:
            if abs(nch * f - round(nch * f)) < 1e-9 and round(nch * f) % (s * WK) == 0:
                proxy, n, k = "k", n_full, int(round(nch * f)) * 64
            else:
                step = rbw * 16
                proxy, n, k = "n", max(step, int(round(n_full * f / step)) * step), k_full
            bf = (n * k) / (n_full * k_full)
            w = torch.randn((n, k), generator=gen, device=dev) / k ** 0.5
            x = torch.randn((m, k), generator=gen, device=dev).to(torch.bfloat16)
            if hilo:
                hi = w.to(torch.bfloat16)
                lo = (w - hi.float()).to(torch.bfloat16)
                wp = R._lsk_pack_hilo(hi, lo)
                ref = x.double() @ w.double().T
            else:
                wb = w.to(torch.bfloat16)
                wp = R._lsk_pack(wb)
                ref = x.double() @ wb.double().T
            if not R._lsk_ok(m, n, k, cfg, hilo):
                print(f"lsk_bytes: {layer} m{m} f{f}: cfg {cfg} not valid at n={n} k={k}, skipped")
                continue
            o = R._lsk_run(cfg, x, wp, n, hilo)
            torch.cuda.synchronize()
            err = float((o.double() - ref).norm() / ref.norm())
            if not err < 5e-3:
                print(f"lsk_bytes: {layer} m{m} f{f}: BAD rel err {err:.2e}, skipped")
                continue
            keep.append((w, x, wp))
            rows.append(dict(key=f"{layer}:{m}", layer=layer, m=m, frac=f, proxy=proxy, n=n, k=k, byte_frac=bf,
                             cfg=list(cfg), err=err, fn=(lambda cfg=cfg, x=x, wp=wp, n=n, hilo=hilo:
                                                          R._lsk_run(cfg, x, wp, n, hilo))))
    graphs = [LU.capture(r["fn"]) for r in rows]
    empty = LU.empty_us()
    ts = [[] for _ in rows]
    for _ in range(a.rounds):
        for i, g in enumerate(graphs):
            ts[i].append(LU.time_graph(g, reps=a.reps)["med"])
    for r, t in zip(rows, ts):
        r["t_us"] = statistics.median(t)
        r["net_us"] = r["t_us"] - empty
        r.pop("fn")
    del graphs
    # --------------------------------------------------------------------------------------------- summary
    per = {}
    for r in rows:
        per.setdefault(r["key"], {})[r["frac"]] = r
    res = {}
    for key, fr in per.items():
        if 1.0 not in fr:
            continue
        r1 = fr[1.0]
        e = dict(t100=round(r1["t_us"], 3), net100=round(r1["net_us"], 3), cfg=r1["cfg"],
                 gbps100=round(r1["n"] * r1["k"] * (4 if r1["layer"] == "router" else 2) / (r1["net_us"] * 1e3), 0))
        for f, r in fr.items():
            if f == 1.0:
                continue
            e[f"t{int(f * 100)}"] = round(r["t_us"], 3)
            e[f"proxy{int(f * 100)}"] = r["proxy"]
        if 0.75 in fr:
            r75 = fr[0.75]
            sav = (r1["t_us"] - r75["t_us"]) * 0.25 / max(1e-9, 1 - r75["byte_frac"])
            e["saving25"] = round(sav, 3)
            e["bytes_prop"] = round(sav / (0.25 * r1["net_us"]), 3) if r1["net_us"] > 0 else None
        if 0.5 in fr:
            r50 = fr[0.5]
            e["saving50"] = round(r1["t_us"] - r50["t_us"], 3)
        res[key] = e
    S = dict(pins_ok=pins_ok, gpu=torch.cuda.get_device_name(0), empty_us=round(empty, 3), lsk_build_s=round(t_build, 1),
             allowance_us=a.allowance_us, shapes=res, wall_s=round(time.time() - t0, 1))
    try:
        base = CP.judge_shapes(a.base_profile)
        over = {}
        for (load, layer, m), v in base.items():
            e = res.get(f"{layer}:{m}")
            if e and e.get("saving25") is not None:
                # a 12-bit stream cannot save more than 25 % of the shape's judge time
                sav = min(max(0.0, e["saving25"] - a.allowance_us), 0.25 * v["ours_us"])
                over[(load, layer, m)] = v["ours_us"] - sav
        sp0, sp1 = CP.problem_speedup(base), CP.problem_speedup(base, over)
        S.update(base_profile=a.base_profile, base_speedup=round(sp0, 4), proj_speedup_upper=round(sp1, 4),
                 proj_gain_pct=round(100 * (sp1 / sp0 - 1), 2))
    except Exception as ex:  # noqa: BLE001
        print(f"lsk_bytes: projection failed: {type(ex).__name__}: {ex}")
    print(f"{'shape':<14}{'cfg':<16}{'t100':>8}{'t75':>8}{'t50':>8}{'proxy':>6}{'sav25':>8}{'prop':>6}{'GB/s':>7}")
    for key, e in res.items():
        print(f"{key:<14}{str(e['cfg']):<16}{e['t100']:>8.2f}{e.get('t75', float('nan')):>8.2f}"
              f"{e.get('t50', float('nan')):>8.2f}{e.get('proxy75', '-'):>6}{e.get('saving25', float('nan')):>8.2f}"
              f"{e.get('bytes_prop') or float('nan'):>6.2f}{e['gbps100']:>7.0f}")
    if "proj_speedup_upper" in S:
        g = S["proj_gain_pct"]
        rule = ("build lsk-cz tonight, test it Sunday (sun.lskcz_lab, then a bf16 tournament)" if g >= 3.0 else
                "build lsk-cz only for the shapes with saving25 - allowance >= 1 us" if g >= 1.5 else
                "park compression for bf16_proj (format solved, the kernel gain is not there)")
        print(f"DECISION lsk-cz upper bound: {S['base_speedup']:.4f} -> {S['proj_speedup_upper']:.4f} "
              f"({g:+.2f}%) -> {rule}")
        S["decision"] = rule
    json.dump(S, open(os.path.join(out_dir, "lsk_bytes_summary.json"), "w"), indent=1, default=str)
    flat = {k: v for k, v in S.items() if k != "shapes"}
    flat["saving25"] = {k: e.get("saving25") for k, e in res.items()}
    flat["bytes_prop"] = {k: e.get("bytes_prop") for k, e in res.items()}
    print("METRICS_JSON " + json.dumps(flat, default=str))
    if not res:
        sys.exit(1)


if __name__ == "__main__":
    main()
