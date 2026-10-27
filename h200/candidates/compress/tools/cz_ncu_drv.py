#!/usr/bin/env python3
"""Profiling driver for compress.sat.ncu_czk (run under ncu by cz_ncu.sh; MEASUREMENT ONLY).

  python cz_ncu_drv.py [--shapes pooler:1,pooler:32] [--from cz_lab_summary.json] [--no-lsk] [--iters 1]
                       [--order-out ORDER.json] [--no-profile]
  python cz_ncu_drv.py --summarize FAST.csv --order ORDER.json [--out SUMMARY.json]

Per shape, one eager launch each, inside one cudaProfilerStart/Stop range (ncu --profile-from-start off; ncu's
--cache-control all gives every kernel a cold L2): the Triton incumbent (round-1 TUNED = submission.py), czk mode 1
(compressed, register prefetch), czk mode 0 (the same kernel on plain bf16 fragments), czk mode 5 (compressed,
cp.async ring), and lsk (bf16 best, cand_r2g table config) when it builds. czk configs: the rental's cz_lab summary
(--from) if present, else the judge's own best of check 18233e6c (dev/compress/profiles/cz_check2.*.log).
--summarize maps the ncu CSV rows back to (shape, kernel) and prints DRAM %, bytes vs ideal, issue %, top stalls and a
DRAM- / issue- / latency-bound verdict per kernel.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import czpins as CP  # noqa: E402

LAYERS = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
STALL_RX = re.compile(r"smsp__average_warps_issue_stalled_(\w+?)_per_issue_active\.ratio")


def _cfg(s):
    m = re.fullmatch(r"r(\d+)k(\d+)s(\d+)u(\d+)", s or "")
    return tuple(int(v) for v in m.groups()) if m else None


def judge_cfgs():
    from cz_lab import parse_main
    p = os.path.join(CP.REPO, CP.CZ2_JUDGE_LOG)
    if not os.path.exists(p):
        return {}
    return {f"{k[0]}:{k[1]}": {"m1": _cfg(d["pre"].get("comp", (0, ""))[1])}
            for k, d in parse_main(open(p, errors="replace").read()).items()}


def run(a):
    import torch

    L = CP.load_pinned("lab_cz2.py", "lab_cz2")
    L.OPT["max_stages"] = 8 if torch.cuda.get_device_properties(0).shared_memory_per_block_optin >= 200 * 1024 else 2
    L._build()
    R = None
    if not a.no_lsk:
        try:
            R = CP.load_pinned("cand_r2g.py", "cand_r2g_pinned")
            if R._lsk_build() is None:
                print(f"cz_ncu_drv: lsk unavailable ({R._LSK_ERR[:120]}); profiling without it")
                R = None
        except Exception as e:  # noqa: BLE001
            print(f"cz_ncu_drv: lsk import failed ({type(e).__name__}: {e}); profiling without it")
            R = None
    rental = {}
    if a.from_ and os.path.exists(a.from_):
        rental = json.load(open(a.from_)).get("shapes", {})
        print(f"cz_ncu_drv: czk configs from {a.from_}")
    jc = judge_cfgs()
    dev = "cuda"
    ctx = L.Ctx(dev)
    launches, keep = [], []
    for sh in a.shapes.split(","):
        layer, m = sh.split(":")[0], int(sh.split(":")[1])
        key = f"{layer}:{m}"
        w = L.synth_weights(layer, device=dev)
        enc, wp = L.encode(w), L.encode_plain(w)
        n, k = w.shape
        nn = L.n_for(layer, m)
        x = L.make_x(m, k, dev, seed=100 + m)
        ref = x.double() @ w[:nn].double().T
        mt = L.mt_for(m)
        rc = rental.get(key, {}).get("cfg", {})
        c1 = _cfg(rc.get("m1_regpf")) or jc.get(key, {}).get("m1") or L.cands(nn, k, m)[0]
        c5 = _cfg(rc.get("m5_cpasync")) or L.cands_ca(nn, k, m)[0]
        empty = dict(off=torch.zeros((nn // 16) * 16 + 1, dtype=torch.int32, device=dev),
                     rc=torch.zeros(1, dtype=torch.int32, device=dev), v=torch.zeros(1, device=dev), max=0)
        seg1, seg5 = L.segments(enc, nn, c1[0], c1[2]), L.segments(enc, nn, c5[0], c5[2])
        ideal_c = (nn * k * 12) / 8 / 2**20  # MB of planes for the rows used
        ideal_p = nn * k * 2 / 2**20
        cands = [
            ("inc", "_skinny_kernel", str(L.INC[(layer, m)]), ideal_p,
             lambda x=x, w=w, nn=nn, layer=layer, m=m: L.run_inc(x, w[:nn], L.INC[(layer, m)], ctx)),
            ("czk1", f"czk_m1_t{mt}_u{c1[3]}", L._c(c1), ideal_c,
             lambda x=x, enc=enc, nn=nn, c=c1, sg=seg1: L.run_cz(x, enc["s"], enc["c"], nn, c, 1, sg, enc, ctx)),
            ("czk0", f"czk_m0_t{mt}_u{c1[3]}", L._c(c1), ideal_p,
             lambda x=x, wp=wp, nn=nn, c=c1, sg=empty: L.run_cz(x, wp, wp, nn, c, 0, sg, None, ctx)),
            ("czk5", f"czk_m5_t{mt}_u{c5[3]}", L._c(c5), ideal_c,
             lambda x=x, enc=enc, nn=nn, c=c5, sg=seg5: L.run_cz(x, enc["s"], enc["c"], nn, c, 5, sg, enc, ctx)),
        ]
        if R is not None:
            bucket = next(b for b in R.M_BUCKETS if m <= b)
            ent = R.LSK_TABLE.get((layer, bucket))
            if ent and ent[0] == "lsk" and R._lsk_ok(m, nn, k, ent[1], False):
                lp = R._lsk_pack(w[:nn].contiguous())
                keep.append(lp)
                cands.append(("lsk", "lsk_kernel", str(ent[1]), ideal_p,
                              lambda x=x, lp=lp, nn=nn, c=ent[1]: R._lsk_run(c, x, lp, nn, False)))
        for tag, kname, cfg, ideal, fn in cands:
            try:
                o = fn()
                torch.cuda.synchronize()
                e = float((o.double() - ref).norm() / ref.norm())
            except Exception as ex:  # noqa: BLE001
                print(f"cz_ncu_drv: {key} {tag} failed: {type(ex).__name__}: {str(ex)[:100]}")
                continue
            if not e < 5e-3:
                print(f"cz_ncu_drv: {key} {tag} BAD rel err {e:.2e}: not profiled")
                continue
            fn()
            launches.append(dict(shape=key, tag=tag, kernel=kname, cfg=cfg, ideal_mb=round(ideal, 2), fn=fn))
        keep += [w, enc, wp, x]
    torch.cuda.synchronize()
    order = []
    if not a.no_profile:
        torch.cuda.cudart().cudaProfilerStart()
    for it in range(a.iters):
        for ln in launches:
            ln["fn"]()
            torch.cuda.synchronize()
            if it == 0:
                order.append({k: v for k, v in ln.items() if k != "fn"})
    if not a.no_profile:
        torch.cuda.cudart().cudaProfilerStop()
    for i, o in enumerate(order):
        print(f"NCU_ORDER {i} {o['shape']} {o['tag']} {o['kernel']} {o['cfg']} ideal_mb={o['ideal_mb']}")
    if a.order_out:
        json.dump(dict(order=order, iters=a.iters), open(a.order_out, "w"), indent=1)


def _f(v):
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return None


def summarize(a):
    rows = list(csv.reader(open(a.summarize, errors="replace").read().splitlines()))
    h = next((i for i, r in enumerate(rows) if r and r[0] == "ID"), None)
    if h is None:
        print("cz_ncu_drv: no ncu rows")
        sys.exit(1)
    head, body = rows[h], rows[h + 1:]
    if body and body[0] and body[0][0] == "":
        body = body[1:]
    recs = [dict(zip(head, r)) for r in body if r and r[0]]
    order = json.load(open(a.order))["order"] if a.order and os.path.exists(a.order) else []
    out, j = {}, 0
    for rec in recs:
        name = rec.get("Kernel Name", "")
        lab = None
        while j < len(order):  # launch order; skip order entries ncu did not see
            o = order[j]
            j += 1
            if o["kernel"] in name:
                lab = o
                break
        key = f"{lab['shape']}:{lab['tag']}" if lab else name[:40]
        if key in out:
            continue  # later iterations
        t = _f(rec.get("gpu__time_duration.sum"))
        rd = _f(rec.get("dram__bytes_read.sum"))
        st = sorted(((STALL_RX.match(c).group(1), _f(v) or 0.0) for c, v in rec.items() if STALL_RX.match(c)),
                    key=lambda kv: -kv[1])
        dram = _f(rec.get("dram__throughput.avg.pct_of_peak_sustained_elapsed"))
        issue = _f(rec.get("smsp__issue_active.avg.pct_of_peak_sustained_active"))
        alu = _f(rec.get("sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active"))
        if dram is not None and dram >= 70:
            v = "DRAM-bound"
        elif (issue or 0) >= 50 or (alu or 0) >= 50:
            v = "issue/ALU-bound"
        else:
            v = f"latency-bound ({st[0][0] if st else '?'})"
        out[key] = dict(kernel=name[:60], cfg=lab["cfg"] if lab else None, us=round(t / 1e3, 2) if t else None,
                        dram_pct=dram, read_mb=round(rd / 2**20, 1) if rd else None,
                        read_vs_ideal=round(rd / 2**20 / lab["ideal_mb"], 3) if rd and lab else None,
                        tbps=round(rd / t / 1e3, 2) if rd and t else None, sm_pct=_f(rec.get(
                            "sm__throughput.avg.pct_of_peak_sustained_elapsed")), issue_pct=issue, alu_pct=alu,
                        warps_active_pct=_f(rec.get("sm__warps_active.avg.pct_of_peak_sustained_active")),
                        regs=_f(rec.get("launch__registers_per_thread")),
                        top_stalls=[(s, round(x, 2)) for s, x in st[:3]], verdict=v)
    print(f"{'kernel':<22}{'us':>7}{'DRAM%':>7}{'TB/s':>6}{'MB':>7}{'xideal':>7}{'issue%':>7}{'alu%':>6}{'regs':>5}"
          "  top stalls -> verdict")
    for k, r in out.items():
        print(f"{k:<22}{r['us'] or 0:>7.2f}{r['dram_pct'] or 0:>7.1f}{r['tbps'] or 0:>6.2f}{r['read_mb'] or 0:>7.1f}"
              f"{r['read_vs_ideal'] or 0:>7.2f}{r['issue_pct'] or 0:>7.1f}{r['alu_pct'] or 0:>6.1f}"
              f"{r['regs'] or 0:>5.0f}  {' '.join(f'{s}={x}' for s, x in r['top_stalls'])} -> {r['verdict']}")
    dec = []
    for k, r in out.items():
        if k.endswith(":czk1"):
            sh = k[:-5]
            ls = out.get(sh + ":lsk")
            msg = f"{sh} czk compressed is {r['verdict']}"
            if r["verdict"] == "DRAM-bound":
                msg += " -> decode is not the limiter; Sunday effort goes into the streaming structure (lsk-cz)"
            elif r["verdict"].startswith("issue"):
                msg += " -> decode/issue cost matters on Hopper: lsk-cz must budget ALU (cheaper decode, fewer warps)"
            else:
                msg += " -> load latency (x / W prefetch depth) limits it, not bytes or ALU"
            if ls:
                msg += f"; lsk on plain bf16 is {ls['verdict']} at {ls['dram_pct']}% DRAM"
            dec.append(msg)
    for d in dec:
        print("DECISION " + d)
    if a.out:
        json.dump(dict(kernels=out, decisions=dec), open(a.out, "w"), indent=1)
    flat = {f"{k}.{f}": r[f] for k, r in out.items() for f in ("us", "dram_pct", "issue_pct", "read_vs_ideal")}
    flat["verdicts"] = {k: r["verdict"] for k, r in out.items()}
    print("METRICS_JSON " + json.dumps(flat, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="pooler:1,pooler:32")
    ap.add_argument("--from", dest="from_", default=None)
    ap.add_argument("--no-lsk", action="store_true")
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--order-out", default=None)
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--summarize", default=None)
    ap.add_argument("--order", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.summarize:
        summarize(a)
    else:
        CP.check_pins(["lab_cz2.py", "labutil.py", "cand_r2g.py"])
        if not CP.have_cuda_bindings():
            print("cz_ncu_drv: cuda.bindings missing (bare mode?)")
            sys.exit(3)
        run(a)


if __name__ == "__main__":
    main()
