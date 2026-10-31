#!/usr/bin/env python3
"""XP2 v2 driver (v2: gross+net samples, per-cell clean-window markers from nvidia-smi's clock, loaded-so identity in the nsys schedule, 7 scenarios incl. the
BF16-midpoint adversary, per-case bound; kernel byte-identical to v1): controlled consumer-only test of ONE shared max/rescale across TWO key tiles (XP2_PREREG.md). GPU modes: H200 only.

  python3 xp2_run.py --mode warm    --so SO --out DIR            gates (SASS, static, per-arm numerics) + short timing; the throwaway
                                                                 warm-up process after a VM restart (RUN_TEMPLATE 4)
  python3 xp2_run.py --mode measure --so SO --out DIR --block 1|2 [--reps 200]   clean CUDA-graph timing, no profiler
  python3 xp2_run.py --mode nsys    --so SO --out DIR            the profiled pass (run under `nsys profile`), apart from timing
  python3 xp2_run.py --mode static  --so SO --out DIR --tag T    static resource report of a second build (natural registers), no timing
  python3 xp2_run.py --mode gate-only --sass FILE [--arch-ok]    CPU only: the SASS gate on a cuobjdump text file (local preflight)

Every gate failure is fail-stop (exit 3, nothing re-rolled). Arms, shapes, bounds and thresholds are fixed in code AND hashed in the prereg.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import xp2_ref as ref  # noqa: E402
import xp2_util as xu  # noqa: E402

NS = (1, 2, 4, 8)                                   # n8 query blocks per warp (queries/warp = 8*NB)
VARIANTS = [(1, 0), (1, 1), (2, 0), (2, 1)]         # (grouping, twin tag); index order = the C++ arm table order
SHAPES = {"short": {"nt": 2, "reps": 256}, "long": {"nt": 1024, "reps": 1}}
EXPECT_MINB = {"warm": 2, "measure": 2, "nsys": 2, "static": 1}
EXPECT_SMS = 132
NAME_RE = re.compile(r"pair_kernelILi(\d+)ELi(\d+)ELi(\d+)E|pair_kernel<\s*(\d+),\s*(\d+),\s*(\d+)\s*>")
ISO_KEYS = ("HMMA", "LDSM", "LDS", "LDG", "STG", "STS", "BAR")          # must be equal G1 vs G2, else the config is CONFOUNDED
DIR_KEYS = ("MUFU", "SHFL", "FMUL")                                     # must be strictly higher in G1 (the removed work), else fatal
DELTA_KEYS = ("MUFU", "SHFL", "FMUL", "FFMA", "FADD", "FMNMX", "F2FP", "LDL", "STL", "_total")
SEED = 20261031
REPS_REQUIRED = 200                                   # the analyzer demands exactly this many rounds per cell and block
VERDICT_NBS = (1, 2)                                # configs the verdict may use (no spills at the timed MINB=2 build); NB 4, 8 = informational


STAMP_RE = re.compile(r"^(@!?U?P[0-9T] )?(?:MOV|IMAD\.MOV\.U32) R\d+, (?:RZ, RZ, )?0x([0-9a-f]+) ;$")


def twin_listing_errors(tag, a, b):
    """machine-code level A/A claim: the twin differs from its control in EXACTLY one instruction, the kernel-identity stamp MOV whose immediate differs only by
    the TAG bit (xor 1). Anything else (a changed operand with the same opcode histogram included) is fatal."""
    if len(a) != len(b):
        return [f"{tag}: A/A twin has {len(b)} instructions vs control {len(a)}"]
    d = [(x, y) for x, y in zip(a, b) if x != y]
    if len(d) != 1:
        return [f"{tag}: A/A twin differs from its control in {len(d)} instructions (expected exactly the stamp MOV)"]
    ma, mb = STAMP_RE.match(d[0][0]), STAMP_RE.match(d[0][1])
    if not (ma and mb and ma.group(1) == mb.group(1) and int(ma.group(2), 16) ^ int(mb.group(2), 16) == 1):
        return [f"{tag}: the single differing A/A instruction is not the TAG stamp MOV: {d[0]}"]
    return []


def aname(nb, g, tag):
    return f"NB{nb}_G{g}" + ("_twin" if tag else "")


class Gate(Exception):
    pass


def fail(msg):
    print(f"XP2 GATE FAIL: {msg}", flush=True)
    raise Gate(msg)


# ------------------------------------------------------------------------------------------------ SASS gate (text only)
def sass_gate(sass_txt: str) -> dict:
    hist = xu.sass_hist(sass_txt)
    lst = xu.sass_listing(sass_txt)
    by, byl = {}, {}
    for fn, h in hist.items():
        m = NAME_RE.search(fn)
        if m:
            by[tuple(int(x) for x in m.groups() if x is not None)] = h
            byl[tuple(int(x) for x in m.groups() if x is not None)] = lst.get(fn, [])
    fatal, cfgs = [], {}
    for nb in NS:
        reasons, h = [], {}
        for g, tag in VARIANTS:
            v = by.get((nb, g, tag))
            if v is None:
                fatal.append(f"{aname(nb, g, tag)}: no function in SASS")
            h[(g, tag)] = v
        if any(v is None for v in h.values()):
            continue
        for g in (1, 2):
            if h[(g, 0)] != h[(g, 1)]:
                fatal.append(f"NB{nb} G{g}: A/A twin SASS histogram differs from its control")
            fatal += twin_listing_errors(f"NB{nb} G{g}", byl[(nb, g, 0)], byl[(nb, g, 1)])
        a, b = h[(1, 0)], h[(2, 0)]
        for k in ISO_KEYS:
            if a.get(k, 0) != b.get(k, 0):
                reasons.append(f"{k}: G1 {a.get(k, 0)} != G2 {b.get(k, 0)} (loads/MMA/stores differ between arms)")
        for k in DIR_KEYS:
            if not a.get(k, 0) > b.get(k, 0):
                msg = f"{k} G1 {a.get(k, 0)} !> G2 {b.get(k, 0)} (removed work not removed)"
                if nb in VERDICT_NBS:
                    fatal.append(f"NB{nb}: {msg}")
                else:
                    reasons.append(msg)             # spilled mappings: compiler rematerialisation can blur the delta; informational
        cfgs[str(nb)] = {"isolated": not reasons, "reasons": reasons,
                         "delta_g1_minus_g2": {k: a.get(k, 0) - b.get(k, 0) for k in DELTA_KEYS},
                         "g1": {k: a.get(k, 0) for k in DELTA_KEYS + ISO_KEYS}, "g2": {k: b.get(k, 0) for k in DELTA_KEYS + ISO_KEYS}}
    return {"fatal": fatal, "configs": cfgs, "pass": not fatal}


# ------------------------------------------------------------------------------------------------ device rig
class Rig:
    def __init__(self, so_path: Path, expect_minb: int):
        import torch
        self.torch = torch
        assert torch.cuda.is_available(), "no CUDA device"
        self.dev = torch.device("cuda")
        self.sms = torch.cuda.get_device_properties(0).multi_processor_count
        self.lib = ctypes.CDLL(str(so_path))
        L = self.lib
        L.xp2_num_arms.restype = ctypes.c_int
        L.xp2_build_minb.restype = ctypes.c_int
        L.xp2_arm_info.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        L.xp2_arm_info.restype = ctypes.c_int
        L.xp2_launch.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.xp2_launch.restype = ctypes.c_int
        if L.xp2_num_arms() != 16:
            fail(f"num_arms {L.xp2_num_arms()} != 16")
        self.minb = L.xp2_build_minb()
        if self.minb != expect_minb:
            fail(f"loaded binary has XP2_MINB={self.minb}, expected {expect_minb} (wrong build)")
        self.arms = []
        for i in range(16):
            buf = (ctypes.c_int * 10)()
            rc = L.xp2_arm_info(i, buf)
            if rc:
                fail(f"xp2_arm_info({i}) rc={rc}")
            nb, g, tag, regs, occ, smem, local, ssmem, thr, qg = list(buf)
            want = (NS[i // 4],) + VARIANTS[i % 4]
            if (nb, g, tag) != want:
                fail(f"arm {i}: binary says (NB,G,TAG)=({nb},{g},{tag}), driver expects {want}")
            self.arms.append({"idx": i, "NB": nb, "G": g, "TAG": tag, "regs": regs, "occ": occ, "smem": smem, "local": local,
                              "static_smem": ssmem, "threads": thr, "QG": qg, "name": aname(nb, g, tag),
                              "grid": self.sms * max(occ, 1), "GW": qg // (8 * nb)})
        self._bufs = {}

    def buffers(self, arm):
        """per-arm output buffers (own memory per arm: no cross-arm write sharing)."""
        key = arm["name"]
        if key not in self._bufs:
            t = self.torch
            grid, nb = arm["grid"], arm["NB"]
            self._bufs[key] = {
                "out": t.zeros(grid * 8 * 8 * nb * 64, dtype=t.bfloat16, device=self.dev),
                "chk": t.zeros(grid * 256, dtype=t.int32, device=self.dev),
                "meta": t.zeros(grid, dtype=t.int32, device=self.dev),
                "st": [t.zeros(grid * 256 * nb * 18, dtype=t.float32, device=self.dev) for _ in range(2)]}
        return self._bufs[key]

    def launch(self, arm, dS, dV, nt, reps, st_in=None, st_out=None, stream=None):
        b = self.buffers(arm)
        st = self.torch.cuda.current_stream().cuda_stream if stream is None else stream
        ptr = lambda x: None if x is None else ctypes.c_void_p(x.data_ptr())  # noqa: E731
        rc = self.lib.xp2_launch(arm["idx"], ptr(dS), ptr(dV), ptr(st_in), ptr(st_out), ptr(b["out"]), ptr(b["chk"]), ptr(b["meta"]),
                                 nt, reps, arm["grid"], ctypes.c_void_p(st))
        if rc:
            fail(f"launch {arm['name']} rc={rc}")

    def upload(self, S, V):
        t = self.torch
        return (t.from_numpy(np.ascontiguousarray(S, dtype=np.float32)).to(self.dev),
                t.from_numpy(np.ascontiguousarray(V, dtype=np.float32)).to(self.dev).to(t.bfloat16))


def check_static(rig: Rig, tag: str):
    """resources per arm; recorded, with hard gates only for what makes the harness meaningless."""
    errs, cfg = [], {}
    if rig.sms != EXPECT_SMS and not _local_smoke():
        errs.append(f"expected {EXPECT_SMS} SMs (H200), got {rig.sms}")
    for i in range(0, 16, 4):
        grp = rig.arms[i:i + 4]
        nb = grp[0]["NB"]
        for a in grp:
            if a["occ"] < 1:
                errs.append(f"{a['name']}: occupancy 0")
            if a["threads"] != 256:
                errs.append(f"{a['name']}: threads {a['threads']}")
        for x, y in ((grp[0], grp[1]), (grp[2], grp[3])):
            for k in ("regs", "occ", "local", "smem"):
                if x[k] != y[k]:
                    errs.append(f"A/A twins {x['name']} / {y['name']} differ in {k}: {x[k]} vs {y[k]}")
        reasons = []
        if grp[0]["occ"] != grp[2]["occ"]:
            reasons.append(f"occupancy G1 {grp[0]['occ']} != G2 {grp[2]['occ']}")
        if grp[0]["smem"] != grp[2]["smem"]:
            reasons.append("dynamic smem differs between arms")
        cfg[str(nb)] = {"static_isolated": not reasons, "reasons": reasons,
                        "regs_g1": grp[0]["regs"], "regs_g2": grp[2]["regs"], "spill_bytes_g1": grp[0]["local"],
                        "spill_bytes_g2": grp[2]["local"], "occ_g1": grp[0]["occ"], "occ_g2": grp[2]["occ"], "smem": grp[0]["smem"]}
    return {"errors": errs, "configs": cfg, "tag": tag}


def _local_smoke():
    import os
    return os.environ.get("XP2_LOCAL_SMOKE") == "1"          # root's optional non-H200 smoke; NEVER evidence about the H200


# ------------------------------------------------------------------------------------------------ numerics
def thread_maps(nb):
    """per lane, per element e=(nb,mt,i): the (q, d) of the output element and the lane's expected checksum index."""
    lane = np.arange(32)
    g, t = lane >> 2, lane & 3
    q, d = [], []
    for b in range(nb):
        for mt in range(4):
            for i in range(4):
                q.append(b * 8 + 2 * t + (i & 1))
                d.append(mt * 16 + g + (8 if (i >> 1) else 0))
    return np.stack(q, 1), np.stack(d, 1)               # (32, 16*nb)


def read_out(rig: Rig, arm, reps):
    """-> (QG,64) float32 from CTA 0, plus the cross-CTA / cross-warp / checksum checks. Raises Gate on a violated invariant."""
    t = rig.torch
    b = rig.buffers(arm)
    nb, grid, gw = arm["NB"], arm["grid"], arm["GW"]
    t.cuda.synchronize()
    meta = b["meta"].cpu().numpy()
    want = (nb << 8) | (arm["G"] << 4) | arm["TAG"]
    if not np.all(meta == want):
        fail(f"{arm['name']}: kernel identity stamp {sorted(set(meta.tolist()))[:4]} != {want} (wrong kernel ran)")
    o = b["out"].view(grid, 8, 8 * nb, 64).float().cpu().numpy()
    if not np.all(np.isfinite(o)):
        fail(f"{arm['name']}: non-finite output")
    if not np.array_equal(o, np.broadcast_to(o[0:1], o.shape)):
        fail(f"{arm['name']}: CTAs disagree bitwise (identical inputs, no atomics: a race or a bad index)")
    for w in range(8):
        if not np.array_equal(o[0, w], o[0, w % gw]):
            fail(f"{arm['name']}: warp {w} output differs from warp {w % gw} (same group rows)")
    qs, ds = thread_maps(nb)
    bits = (np.ascontiguousarray(o[0]).view(np.uint32) >> 16)                # (8 warps, 8nb, 64)
    ck = b["chk"].view(grid, 256).cpu().numpy().astype(np.uint32)
    if not np.array_equal(ck, np.broadcast_to(ck[0:1], ck.shape)):
        fail(f"{arm['name']}: checksums differ between CTAs")
    for w in range(8):
        exp = (bits[w][qs, ds].sum(axis=1).astype(np.uint64) * reps) & 0xFFFFFFFF
        if not np.array_equal(ck[0, w * 32:(w + 1) * 32].astype(np.uint64), exp):
            fail(f"{arm['name']}: warp {w} per-rep checksum != reps x final output bits (reps produced different results)")
    return np.concatenate([o[0, wg] for wg in range(gw)], axis=0)


def numerics_arm(rig: Rig, arm, rows, errs):
    """every scenario x chain via eager launches with state carried through global memory between launches."""
    t = rig.torch
    nb, QG = arm["NB"], arm["QG"]
    b = rig.buffers(arm)
    for scn in ref.SCENARIOS:
        for ch in ("A", "B"):
            la = ref.make_case(scn, QG, ch, SEED + QG)
            for li, (S, V, nt) in enumerate(la):
                dS, dV = rig.upload(S, V)
                rig.launch(arm, dS, dV, nt, 1, None if li == 0 else b["st"][(li - 1) % 2], b["st"][li % 2])
            out = read_out(rig, arm, 1)
            ok, ratio, det = ref.check_against_ref(out, la, f"{arm['name']} {scn}/{ch}")
            rows.append({"arm": arm["name"], "scenario": scn, "chain": ch, "ok": ok, "ratio": ratio, "K": ref.ref_fp64(la)[2]})
            if not ok:
                errs.append(det)
            rows[-1]["out"] = out


def agree_arms(rows, errs):
    """G1 and G2 (and their twins) must each be within tau of the reference, so within 2 tau of each other."""
    by = {}
    for r in rows:
        by.setdefault((r["arm"].split("_")[0], r["scenario"], r["chain"]), {})[r["arm"]] = r
    for (nbk, scn, ch), d in by.items():
        QG = 8 if nbk == "NB1" else 64
        la = ref.make_case(scn, QG, ch, SEED + QG)
        _, cond, K = ref.ref_fp64(la)
        base = d[f"{nbk}_G1"]["out"].astype(np.float64)
        for nm, r in d.items():
            diff = np.abs(r["out"].astype(np.float64) - base)
            if np.any(diff > 2 * ref.tau_for(la) * cond) or np.any((cond == 0) & (diff != 0)):
                errs.append(f"arm disagreement {nm} vs {nbk}_G1 {scn}/{ch}")
    for r in rows:
        r.pop("out", None)


def shape_data(shape):
    rng = np.random.default_rng(SEED + 99)
    return {nbk: ref.gen_launch("random", 8 if nbk == 1 else 64, 0, rng) for nbk in (1, 2)}


def build_graph(rig: Rig, arm, shape, dS, dV):
    t = rig.torch
    p = SHAPES[shape]
    rig.launch(arm, dS, dV, p["nt"], p["reps"])            # eager warm launch (module load outside capture)
    t.cuda.synchronize()
    g = t.cuda.CUDAGraph()
    with t.cuda.graph(g):
        rig.launch(arm, dS, dV, p["nt"], p["reps"])
    return g


def check_graph_output(rig: Rig, arm, shape, g, S, V, errs, rows):
    """the executed route: replay the graph that is timed, compare its output with FP64 (expanded ring) under the same bound."""
    p = SHAPES[shape]
    b = rig.buffers(arm)
    b["out"].zero_()
    b["chk"].zero_()
    g.replay()
    out = read_out(rig, arm, p["reps"])
    la = [(S, V, p["nt"])]
    ok, ratio, det = ref.check_against_ref(out, la, f"{arm['name']} graph/{shape}")
    rows.append({"arm": arm["name"], "shape": shape, "ok": ok, "ratio": ratio, "K": p["nt"] * 64, "out": out})
    if not ok:
        errs.append(det)


# ------------------------------------------------------------------------------------------------ timing
def do_timing(rig: Rig, reps: int, block: int, warm_rounds=3):
    timer = xu.Timer()
    ov = timer.measure_overhead()
    data = shape_data(None)
    cells, nrows, errs, windows = {}, [], [], []
    for nb in NS:
        grp = rig.arms[(NS.index(nb)) * 4:(NS.index(nb)) * 4 + 4]
        S, V = data[1 if nb == 1 else 2]
        dS, dV = rig.upload(S, V)
        for shape in SHAPES:
            G = {a["name"]: build_graph(rig, a, shape, dS, dV) for a in grp}
            for a in grp:
                check_graph_output(rig, a, shape, G[a["name"]], S, V, errs, nrows)
            names = [a["name"] for a in grp]
            raw = {n: [] for n in names}
            gross = {n: [] for n in names}
            w0 = xu.smi_timestamp()
            for r in range(-warm_rounds, reps):
                k = (r + block) % 4
                order = names[k:] + names[:k]
                if ((r + block) // 4) % 2:
                    order = order[::-1]
                for n in order:
                    tt = timer.time_graph(G[n])
                    if r >= 0:
                        raw[n].append(tt - ov)
                        gross[n].append(tt)
            # order of arms within a round is not recorded per sample: it is a fixed function of (round, block) re-derived by analyze
            windows.append({"cell": f"NB{nb}/{shape}", "start": w0, "end": xu.smi_timestamp()})
            cells[f"NB{nb}/{shape}"] = {"raw_net_us": raw, "raw_gross_us": gross, "reps": reps}
            print(f"[xp2 B{block}] NB{nb}/{shape}: " + " ".join(f"{n}={statistics.median(raw[n]):.1f}" for n in names), flush=True)
            del G
    for r in nrows:
        r.pop("out", None)
    ov2 = timer.measure_overhead()
    return {"overhead_us_before": ov, "overhead_us_after": ov2, "overhead_is": "one scalar-add kernel graph replay, NOT an empty graph",
            "windows": windows, "cells": cells, "block": block, "reps": reps,
            "graph_numerics": nrows, "graph_numeric_errors": errs}


def do_nsys(rig: Rig, out_dir: Path, so_md5: str, nrep=6):
    t = rig.torch
    timer = xu.Timer()
    timer.measure_overhead(10)
    data = shape_data(None)
    G, up = {}, {}
    for nb in NS:
        S, V = data[1 if nb == 1 else 2]
        up[nb] = rig.upload(S, V)
        for a in rig.arms[NS.index(nb) * 4:NS.index(nb) * 4 + 4]:
            for shape in SHAPES:
                G[(nb, shape, a["name"])] = build_graph(rig, a, shape, *up[nb])
    keys = list(G.keys())
    for k in keys:
        timer.time_graph(G[k])
    t.cuda.synchronize()
    t.cuda.profiler.start()
    sched = []
    for r in range(nrep):
        for k in (keys if r % 2 == 0 else keys[::-1]):
            timer.flush_l2()
            G[k].replay()
            sched.append({"nb": k[0], "shape": k[1], "arm": k[2], "rep": r})
        t.cuda.synchronize()
    t.cuda.profiler.stop()
    t.cuda.synchronize()
    xu.dump(out_dir / "nsys_schedule.json", {"events": sched, "arms": {a["name"]: a for a in rig.arms}, "shapes": SHAPES, "so_md5": so_md5,
                                             "minb": rig.minb, "nrep": nrep})


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["warm", "measure", "nsys", "static", "gate-only"])
    ap.add_argument("--so")
    ap.add_argument("--out")
    ap.add_argument("--block", type=int, default=1)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--tag", default="")
    ap.add_argument("--sass")
    args = ap.parse_args()
    try:
        if args.mode == "gate-only":
            res = sass_gate(Path(args.sass).read_text())
            print(json.dumps({"fatal": res["fatal"], "pass": res["pass"], "configs": {k: {"isolated": v["isolated"], "reasons": v["reasons"], "delta": v["delta_g1_minus_g2"]} for k, v in res["configs"].items()}}, indent=1))
            sys.exit(0 if res["pass"] else 3)
        so, out = Path(args.so), Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        rig = Rig(so, EXPECT_MINB[args.mode])
        st = check_static(rig, args.tag or args.mode)
        sg = sass_gate(xu.sass_text(so))                 # the SASS of the .so that is actually loaded
        suffix = args.mode + (str(args.block) if args.mode == "measure" else "") + (f"_{args.tag}" if args.tag else "")
        xu.dump(out / f"static_gate_{suffix}.json", {"static": st, "sass": sg, "arms": rig.arms, "minb": rig.minb, "sms": rig.sms,
                                                      "so_md5": xu.md5_file(so)})
        if st["errors"]:
            fail("static: " + "; ".join(st["errors"][:6]))
        if not sg["pass"]:
            fail("SASS gate: " + "; ".join(sg["fatal"][:6]))
        print(f"[xp2] 16 arms, MINB={rig.minb}, static + SASS gates pass, SMs={rig.sms}; "
              f"isolated NB = {[k for k, v in sg['configs'].items() if v['isolated'] and st['configs'][k]['static_isolated']]}", flush=True)
        if args.mode == "static":
            print("XP2 STATIC OK", flush=True)
            return
        if args.mode in ("warm", "measure"):
            rows, errs = [], []
            for arm in rig.arms:
                numerics_arm(rig, arm, rows, errs)
            agree_arms(rows, errs)
            xu.dump(out / f"numerics_{suffix}.json", {"rows": rows, "errors": errs})
            if errs:
                fail("NUMERICS: " + "; ".join(errs[:6]) + (f" (+{len(errs) - 6} more)" if len(errs) > 6 else ""))
            print(f"[xp2] numerics ok: {len(rows)} arm x scenario x chain cases, max err/(tau*cond) = {max(r['ratio'] for r in rows):.3f}", flush=True)
        if args.mode == "warm":
            t = do_timing(rig, reps=8, block=0, warm_rounds=1)
            xu.dump(out / "warm_timing.json", t)
            if t["graph_numeric_errors"]:
                fail("GRAPH NUMERICS: " + "; ".join(t["graph_numeric_errors"][:6]))
            xu.dump(out / "arm_info.json", {"arms": rig.arms, "sms": rig.sms})
            print("XP2 WARM OK", flush=True)
        elif args.mode == "measure":
            if (out / f"raw_B{args.block}.json").exists():
                fail(f"raw_B{args.block}.json exists: refusing to overwrite")
            t = do_timing(rig, reps=args.reps, block=args.block)
            t["arms"] = rig.arms
            t["so_md5"] = xu.md5_file(so)
            t["torch"] = rig.torch.__version__
            t["so_minb"] = rig.minb
            xu.dump(out / f"raw_B{args.block}.json", t)
            xu.dump(out / f"clean_window_B{args.block}.json", {"windows": t["windows"], "block": args.block})
            if t["graph_numeric_errors"]:
                fail("GRAPH NUMERICS: " + "; ".join(t["graph_numeric_errors"][:6]))
            print(f"XP2 MEASURE B{args.block} OK", flush=True)
        else:
            do_nsys(rig, out, xu.md5_file(so))
            print("XP2 NSYS PASS OK", flush=True)
    except Gate as e:
        print(f"XP2 INVALID {e}", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
