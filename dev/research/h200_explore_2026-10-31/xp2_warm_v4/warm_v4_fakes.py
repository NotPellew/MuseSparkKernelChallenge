#!/usr/bin/env python3
"""Fake XP2 v2 build / warm payload for the CPU tests of the v3 launcher (stdlib only). The REAL launcher CLI runs these in place of xp2_build.py / xp2_run.py
(the temp tree pins THEIR md5s); FAKE_BUILD / FAKE_RUN / FAKE_MUT / FAKE_MARK in the environment choose the behaviour. Never used on the box."""
import hashlib
import json
import mmap
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

NS = (1, 2, 4, 8)
VARIANTS = ((1, 0), (1, 1), (2, 0), (2, 1))
SCEN = ("equal", "contrast", "outlier", "cancel", "extreme", "random", "midpoint")


def aname(nb, g, t):
    return f"NB{nb}_G{g}" + ("_twin" if t else "")


def md5b(b):
    return hashlib.md5(b).hexdigest()


def arms(sms=132, muts=()):
    out = []
    for i, (nb, (g, t)) in enumerate((nb, v) for nb in NS for v in VARIANTS):
        qg = 8 if nb == 1 else 64
        occ = 2
        out.append({"idx": i, "name": aname(nb, g, t), "NB": nb, "G": g, "TAG": t, "QG": qg, "GW": qg // (8 * nb), "smem": 23040 if nb == 1 else 55296,
                    "threads": 256, "occ": occ, "grid": sms * occ, "regs": (97 if g == 1 else 113) if nb == 1 else 128, "local": 0, "static_smem": 0})
    if "arm_smem" in muts:
        out[0]["smem"] = 1
    if "arm_name" in muts:
        out[3]["name"] = "NB1_G2_twinx"
    if "arm_grid" in muts:
        out[5]["grid"] = 1
    if "twin_regs" in muts:
        out[1]["regs"] = 90
    return out


def spawn(kind, mark):
    if kind == "same_group":
        subprocess.Popen(["bash", "-c", f'trap "" TERM; exec -a {mark} sleep 1000'])
    elif kind == "setsid":
        subprocess.Popen(["bash", "-c", f'trap "" TERM; exec -a {mark} sleep 1000'], start_new_session=True)
    elif kind == "doublefork":
        if os.fork() == 0:
            os.setsid()
            if os.fork() == 0:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                os.execvp("sleep", [mark, "1000"])
            os._exit(0)
    elif kind == "plain":                       # not TERM-resistant, lives 3 s
        subprocess.Popen(["bash", "-c", f"exec -a {mark} sleep 3"], start_new_session=True)
    elif kind == "zombie":                      # double fork; the grandchild exits quickly (becomes an adopted zombie)
        if os.fork() == 0:
            os.setsid()
            if os.fork() == 0:
                time.sleep(0.4)
                os._exit(0)
            os._exit(0)


def write_build(out: Path, mode):
    so = out / "xp2_minb2.so"
    v2 = Path(os.environ["FAKE_V2"])
    kernel = v2 / "xp2_kernels.cu"
    if mode == "rc7":
        sys.exit(7)
    if mode != "noso":
        so.write_bytes(b"\x7fELF-fake" + os.urandom(4096))
    cmd = ["/usr/local/cuda/bin/nvcc", "-O3", "-std=c++17", "-gencode", "arch=compute_90a,code=sm_90a", "-DXP2_MINB=2", "--shared", "-Xcompiler", "-fPIC",
           "-Xptxas", "-v", "-o", str(so), str(kernel)]
    if mode == "wrongflags":
        cmd[4] = "arch=compute_120,code=sm_120"
    if mode == "nominb":
        cmd[5] = "-DXP2_MINB=1"
    src = md5b(kernel.read_bytes()) if mode != "wrongsrc" else "0" * 32
    sm = md5b(so.read_bytes()) if so.exists() and mode != "stale" else "1" * 32
    (out / "build_pins_minb2.json").write_text(json.dumps({"tools": {"nvcc": "nvcc 13.0.88", "torch": "2.14.1"}, "build": {
        "cmd": cmd, "seconds": 1.0, "so_md5": sm, "src_md5": src, "minb": 2, "arch": "sm_90a"}}))
    print("XP2 BUILD OK")


def write_warm(out: Path, so: Path, muts):
    sms = 131 if "sms131" in muts else 132
    a = arms(sms, muts)
    sass_cfg = {str(nb): {"isolated": not (nb == 2 and "nb2_not_iso" in muts), "reasons": [], "delta_g1_minus_g2": {"_total": 24 * nb}} for nb in NS}
    stat_cfg = {str(nb): {"static_isolated": True, "reasons": []} for nb in NS}
    sg = {"static": {"errors": ["boom"] if "static_err" in muts else [], "configs": stat_cfg, "tag": "warm"},
          "sass": {"pass": "sass_fail" not in muts, "fatal": [], "configs": sass_cfg}, "arms": a, "minb": 1 if "minb1" in muts else 2, "sms": sms,
          "so_md5": md5b(so.read_bytes()) if "so_md5" not in muts else "2" * 32}
    (out / "static_gate_warm.json").write_text(json.dumps(sg))
    rows = [{"arm": aname(nb, g, t), "scenario": s, "chain": c, "ok": True, "ratio": 0.3, "K": 1024 if c == "A" else 704, "out": None}
            for nb in NS for g, t in VARIANTS for s in SCEN for c in ("A", "B")]
    for r in rows:
        r.pop("out")
    if "num_dup" in muts:
        rows[5] = dict(rows[4])
    if "num_missing" in muts:
        rows.pop()
    if "num_K" in muts:
        rows[0]["K"] = 1
    if "num_nan" in muts:
        rows[0]["ratio"] = float("nan")
    if "num_ratio2" in muts:
        rows[0]["ratio"] = 2.0
    if "num_notok" in muts:
        rows[0]["ok"] = False
    (out / "numerics_warm.json").write_text(json.dumps({"rows": rows, "errors": ["x"] if "num_errors" in muts else []}))
    if "gr_missing_file" not in muts:
        g = [{"arm": aname(nb, gg, t), "shape": sh, "ok": True, "ratio": 0.2, "K": 128 if sh == "short" else 65536}
             for nb in NS for gg, t in VARIANTS for sh in ("short", "long")]
        if "gr_31" in muts:
            g.pop()
        if "gr_dup" in muts:
            g[3] = dict(g[2])
        if "gr_notok" in muts:
            g[0]["ok"] = False
        if "gr_K" in muts:
            g[0]["K"] = 7
        cells = {f"NB{nb}/{sh}": {"raw_net_us": {}} for nb in NS for sh in ("short", "long")}
        if "cells7" in muts:
            cells.pop("NB8/long")
        (out / "warm_timing.json").write_text(json.dumps({"graph_numerics": g, "graph_numeric_errors": ["e"] if "gr_errors" in muts else [], "cells": cells,
                                                          "THROWAWAY_TIMING_VALUE_MUST_NOT_BE_READ": 123456.0}))
    ai = {"arms": a if "armi_diff" not in muts else a[:15], "sms": sms}
    (out / "arm_info.json").write_text(json.dumps(ai))
    if "log_no_ok" not in muts:
        print("XP2 WARM OK", flush=True)
    else:
        print("XP2 WARM NOT OK", flush=True)


def run_main(argv):
    out = Path(argv[argv.index("--out") + 1])
    so = Path(argv[argv.index("--so") + 1])
    kind = os.environ.get("FAKE_RUN", "ok")
    mark = os.environ.get("FAKE_MARK", "XP2FAKEMARK")
    muts = set(filter(None, os.environ.get("FAKE_MUT", "").split(",")))
    (out / "warm_started").write_text("1")
    f = open(so, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) if "no_map" not in muts else None
    hold = float(os.environ.get("FAKE_HOLD", "1.5"))
    if kind == "rc5":
        sys.exit(5)
    if kind == "hang":
        time.sleep(10_000)
    if kind == "hang_escaped":
        spawn("setsid", mark)
        time.sleep(10_000)
    if kind in ("same_group", "setsid", "doublefork", "plain", "zombie"):
        spawn(kind, mark)
    time.sleep(hold)
    if kind == "swap_so":
        new = so.with_suffix(".new")
        new.write_bytes(so.read_bytes())
        os.replace(new, so)
    if kind == "rewrite_so":
        with open(so, "ab") as g:
            g.write(b"x")
    if kind == "late_exit_after_term":
        signal.signal(signal.SIGTERM, lambda *a: None)
        time.sleep(3)
    write_warm(out, so, muts)
    del mm
