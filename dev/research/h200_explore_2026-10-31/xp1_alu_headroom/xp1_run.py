#!/usr/bin/env python3
"""XP1 driver: ALU-op headroom of a cold-L2 HBM weight stream (see XP1_PREREG.md). GPU modes run on the H200 only.

  python3 xp1_run.py --mode warm    --so SO --out DIR   gates (SASS, emulation, per-arm numerics) + short timing; the
                                                        throwaway warm-up process after a VM restart (RUN_TEMPLATE 4)
  python3 xp1_run.py --mode measure --so SO --out DIR --block 1|2 [--reps 100]    clean CUDA-graph timing, no profiler
  python3 xp1_run.py --mode nsys    --so SO --out DIR            the profiled pass (run under `nsys profile`), apart from timing
  python3 xp1_run.py --mode gate-only --so SO --sass FILE        CPU only: the SASS gate on a cuobjdump text (local preflight)

Every gate failure is fail-stop (exit 3, nothing is re-rolled). Arms and sizes are fixed in code AND hashed in the prereg.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import re
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
import numpy as np  # noqa: E402

import sass_hist  # noqa: E402
import xp1_ref as ref  # noqa: E402
import xp_common as xc  # noqa: E402

# bytes of the real weights this stream stands for (TASK.md shapes): 12-bit planes are 0.75x the BF16 bytes
SIZES = [("unpool_slice_bf16", 2 * 1024 * 4096), ("o_bf16", 2 * 8192 * 1024), ("qkv_12bit", 2304 * 8192 * 3 // 2),
         ("qkv_bf16", 2 * 2304 * 8192), ("pooler_12bit", 4096 * 8192 * 3 // 2), ("pooler_bf16", 2 * 4096 * 8192)]
NS = [4, 8, 9, 12, 16, 20, 28]
ALU_CLASS = ("LOP3", "PRMT", "SHF", "IMAD", "IMAD.U32", "IMAD.X", "IMAD.IADD", "IADD3", "HFMA2")
NAME_RE = re.compile(r"alu_streamILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E")
NSYS_ARMS = [(4, 0, 0, 0), (4, 0, 0, 1), (4, 9, 0, 0), (4, 28, 0, 0), (4, 28, 2, 0), (8, 0, 0, 0), (8, 0, 0, 1), (8, 9, 0, 0),
             (8, 28, 0, 0), (8, 28, 2, 0)]
NSYS_SIZES = ["o_bf16", "qkv_bf16", "pooler_bf16"]
NSYS_REPS = 8


def aname(u, n, m, t):
    return f"U{u}_N{n}_M{m}" + ("_twin" if t else "")


class Gate(Exception):
    pass


def fail(msg):
    print(f"XP1 GATE FAIL: {msg}", flush=True)
    raise Gate(msg)


# ---------------------------------------------------------------------------------------------------- SASS gate
def sass_gate(sass_txt: str, arms: list) -> dict:
    hist = sass_hist.parse(sass_txt)
    by = {}
    for fn, h in hist.items():
        m = NAME_RE.search(fn)
        if m:
            by[tuple(int(x) for x in m.groups())] = h
    rows, errs = [], []
    for a in arms:
        key = (a["U"], a["N"], a["MIX"], a["TAG"])
        h = by.get(key)
        if h is None:
            errs.append(f"{aname(*key)}: no function in SASS")
            continue
        ctl = by.get((a["U"], 0, 0, 0))
        alu = sum(h.get(c, 0) for c in ALU_CLASS)
        alu_ctl = sum(ctl.get(c, 0) for c in ALU_CLASS)
        delta = alu - alu_ctl
        nominal = 4 * a["U"] * a["N"]
        ldg = h.get("LDG.E.128.CONSTANT", 0)
        row = {"arm": aname(*key), "U": a["U"], "N": a["N"], "MIX": a["MIX"], "TAG": a["TAG"], "ldg128": ldg, "alu": alu,
               "alu_delta_vs_control": delta, "nominal_ops": nominal,
               "sass_alu_per_word": round(delta / (4 * a["U"]), 3), "ratio_to_nominal": round(delta / nominal, 3) if nominal else None,
               "prmt": h.get("PRMT", 0) - ctl.get("PRMT", 0), "shf": h.get("SHF", 0) - ctl.get("SHF", 0),
               "imad_all": sum(h.get(k, 0) for k in ("IMAD", "IMAD.U32")) - sum(ctl.get(k, 0) for k in ("IMAD", "IMAD.U32")),
               "lop3": h.get("LOP3", 0) - ctl.get("LOP3", 0), "total": h.get("_total", 0)}
        if ldg != a["U"]:
            errs.append(f"{row['arm']}: LDG.E.128 count {ldg} != U {a['U']}")
        if a["N"] == 0:
            if a["TAG"] == 1 and {k: v for k, v in h.items()} != {k: v for k, v in ctl.items()}:
                errs.append(f"{row['arm']}: A/A twin SASS differs from control")
        elif a["MIX"] == 3:
            hm = h.get("HMUL2", 0) + h.get("HFMA2", 0) - ctl.get("HMUL2", 0) - ctl.get("HFMA2", 0)
            row["hm_delta"] = hm
            row["sass_alu_per_word"] = round(hm / (4 * a["U"]), 3)       # packed-bf16 ops per 32-bit word (sanitize LOP3s excluded)
            if not (0.95 * nominal <= hm <= 1.1 * nominal):
                errs.append(f"{row['arm']}: HMUL2+HFMA2 delta {hm} outside [0.95,1.1] x nominal {nominal}")
            if row["prmt"] != 0 or row["lop3"] > 10 * a["U"]:
                errs.append(f"{row['arm']}: MIX3 expects no PRMT and <= {10 * a['U']} extra LOP3 (sanitize), got prmt {row['prmt']} lop3 {row['lop3']}")
        else:
            if not (0.75 * nominal <= delta <= 1.6 * nominal):
                errs.append(f"{row['arm']}: ALU delta {delta} outside [0.75,1.6] x nominal {nominal}")
            if a["MIX"] in (0, 1) and a["N"] >= 4 and (row["prmt"] <= 0 or row["shf"] <= 0):
                errs.append(f"{row['arm']}: expected PRMT and SHF in the mix, got prmt {row['prmt']} shf {row['shf']}")
            if a["MIX"] == 2 and (row["prmt"] != 0 or row["shf"] > 1 or row["imad_all"] < 0.9 * nominal):
                errs.append(f"{row['arm']}: IMAD-only mix violated (prmt {row['prmt']} shf {row['shf']} imad {row['imad_all']})")
        rows.append(row)
    return {"rows": rows, "errors": errs, "pass": not errs}


# ---------------------------------------------------------------------------------------------------- device setup
class Rig:
    def __init__(self, so_path: Path):
        import torch
        self.torch = torch
        assert torch.cuda.is_available(), "no CUDA device"
        self.dev = torch.device("cuda")
        self.sms = torch.cuda.get_device_properties(0).multi_processor_count
        self.lib = xc.load_so(so_path)
        L = self.lib
        L.xp1_num_arms.restype = ctypes.c_int
        L.xp1_arm_info.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        L.xp1_arm_info.restype = ctypes.c_int
        L.xp1_launch.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        L.xp1_launch.restype = ctypes.c_int
        L.xp1_opcheck.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        L.xp1_opcheck.restype = ctypes.c_int
        self.arms = []
        for i in range(L.xp1_num_arms()):
            buf = (ctypes.c_int * 8)()
            rc = L.xp1_arm_info(i, buf)
            if rc:
                fail(f"xp1_arm_info({i}) rc={rc}")
            U, N, MIX, TAG, regs, occ, smem, local = list(buf)
            self.arms.append({"idx": i, "U": U, "N": N, "MIX": MIX, "TAG": TAG, "regs": regs, "occ": occ, "smem": smem,
                              "local": local, "name": aname(U, N, MIX, TAG), "grid": self.sms * occ})
        self.part = torch.zeros(self.sms * 16, dtype=torch.int32, device=self.dev)

    def launch(self, arm, src, n16, part=None, stream=None):
        torch = self.torch
        part = self.part if part is None else part
        st = torch.cuda.current_stream().cuda_stream if stream is None else stream
        rc = self.lib.xp1_launch(arm["idx"], ctypes.c_void_p(src.data_ptr()), ctypes.c_longlong(n16),
                                 ctypes.c_void_p(part.data_ptr()), arm["grid"], ctypes.c_void_p(st))
        if rc:
            fail(f"launch {arm['name']} rc={rc}")


def check_arms_static(rig: Rig):
    errs = []
    if rig.sms != 132:
        errs.append(f"expected 132 SMs (H200), got {rig.sms}")
    for a in rig.arms:
        if a["local"] != 0:
            errs.append(f"{a['name']}: local-memory (spill) bytes {a['local']}")
        if a["occ"] < 1:
            errs.append(f"{a['name']}: occupancy 0")
        if a["grid"] * 512 > 132 * 2048 * 2:
            errs.append(f"{a['name']}: implausible grid {a['grid']}")
    if errs:
        fail("; ".join(errs))


# ---------------------------------------------------------------------------------------------------- numerics
def emulation_check(rig: Rig):
    torch = rig.torch
    rng = np.random.default_rng(20261031)
    w = np.concatenate([rng.integers(0, 2**32, 65536, dtype=np.uint64).astype(np.uint32),
                        np.array([0, 1, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF, 0x00FF00FF, 0xDEADBEEF, 0x01020304], dtype=np.uint32)])
    n = int(w.size)
    din = torch.from_numpy(w.view(np.int32).copy()).to(rig.dev)
    dout = torch.zeros(4 * 8 * n, dtype=torch.int32, device=rig.dev)
    rc = rig.lib.xp1_opcheck(ctypes.c_void_p(din.data_ptr()), ctypes.c_void_p(dout.data_ptr()), n,
                             ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    torch.cuda.synchronize()
    if rc:
        fail(f"opcheck rc={rc}")
    got = dout.cpu().numpy().view(np.uint32).reshape(4, 8, n)
    for mix in range(4):
        wi = ref.np_sanitize(w) if mix == 3 else w
        for i in range(8):
            want = ref.np_step(mix, i, wi)
            if not np.array_equal(got[mix, i], want):
                bad = int(np.flatnonzero(got[mix, i] != want)[0])
                fail(f"EMULATION MISMATCH mix {mix} step {i} ({ref.op_name(mix, i)}): word {wi[bad]:#x} gpu {got[mix, i, bad]:#x} "
                     f"numpy {want[bad]:#x}")
    # torch (int64) reference == numpy reference, on a small CPU sample, for every mix at the full chain length
    t = torch.from_numpy(w[:4096].view(np.int32).copy())
    for mix in range(4):
        for nn in (1, 4, 9, 28):
            a, b = ref.np_checksum(mix, nn, w[:4096]), ref.t_checksum(mix, nn, t)
            if a != b:
                fail(f"torch-vs-numpy reference mismatch mix {mix} N {nn}: {a:#x} vs {b:#x}")
    return {"words": n, "steps_checked": 4 * 8, "torch_vs_numpy": "ok"}


def prefix_refs(rig: Rig, words_i32, mix: int):
    """XOR-checksums of chain<mix,N> for N in {0}+NS over all words; one pass up the chain (prefix property)."""
    torch = rig.torch
    x = words_i32.to(torch.int64) & ref.M32
    out = {0: ref._fold(x)}
    if mix == 3:
        x = ref.t_sanitize(x)
    for i in range(max(NS)):
        x = ref.t_step(mix, i, x)
        if (i + 1) in NS:
            out[i + 1] = ref._fold(x)
    return out


def numerics_all(rig: Rig, src, out_dir: Path, tag: str):
    """Every arm x every timing size via the CUDA graph the timing uses (the executed route) vs the torch reference;
    plus every arm on ragged/adversarial small patterns (eager)."""
    torch = rig.torch
    rows, errs = [], []
    # --- timing sizes, through captured graphs
    for sname, nb in SIZES:
        n16 = nb // 16
        words = src[: nb // 4]
        refs = {m: prefix_refs(rig, words, m) for m in range(4)}
        for a in rig.arms:
            part = torch.zeros(rig.sms * 16, dtype=torch.int32, device=rig.dev)
            rig.launch(a, src, n16, part)           # eager warm launch (module load outside capture)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                rig.launch(a, src, n16, part)
            part.zero_()
            g.replay()
            torch.cuda.synchronize()
            got = ref.xor_fold(part[: a["grid"]])
            want = refs[a["MIX"]][a["N"]]
            ok = got == want
            rows.append({"size": sname, "arm": a["name"], "ok": ok, "got": got, "want": want})
            if not ok:
                errs.append(f"{sname}/{a['name']}: {got:#x} != {want:#x}")
            del g
    # --- ragged + adversarial small patterns (eager)
    n16 = 262147                       # not a multiple of any grid stride: exercises the j < n16 tails for every U
    nw = n16 * 4
    pats = {"random": src[:nw].clone(),
            "zeros": torch.zeros(nw, dtype=torch.int32, device=rig.dev),
            "ones": torch.full((nw,), -1, dtype=torch.int32, device=rig.dev),
            "alt80": torch.where(torch.arange(nw, device=rig.dev) % 2 == 0, torch.tensor(-2**31, dtype=torch.int32, device=rig.dev),
                                 torch.tensor(1, dtype=torch.int32, device=rig.dev)),
            "max7f": torch.full((nw,), 0x7FFFFFFF, dtype=torch.int32, device=rig.dev)}
    for pname, buf in pats.items():
        refs = {m: prefix_refs(rig, buf, m) for m in range(4)}
        for a in rig.arms:
            part = torch.zeros(rig.sms * 16, dtype=torch.int32, device=rig.dev)
            rig.launch(a, buf, n16, part)
            torch.cuda.synchronize()
            got = ref.xor_fold(part[: a["grid"]])
            want = refs[a["MIX"]][a["N"]]
            if got != want:
                errs.append(f"pattern {pname}/{a['name']}: {got:#x} != {want:#x}")
        rows.append({"pattern": pname, "arms": len(rig.arms), "ok": not any(e.startswith(f"pattern {pname}") for e in errs)})
    xc.dump(out_dir / f"numerics_{tag}.json", {"rows": rows, "errors": errs, "n_arm_size_graph_checks": len(SIZES) * len(rig.arms)})
    if errs:
        fail("NUMERICS: " + "; ".join(errs[:8]) + (f" (+{len(errs) - 8} more)" if len(errs) > 8 else ""))
    return rows


# ---------------------------------------------------------------------------------------------------- timing
def build_graphs(rig: Rig, src, sizes):
    torch = rig.torch
    G = {}
    for sname, nb in sizes:
        n16 = nb // 16
        for a in rig.arms:
            part = torch.zeros(rig.sms * 16, dtype=torch.int32, device=rig.dev)
            rig.launch(a, src, n16, part)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                rig.launch(a, src, n16, part)
            G[(sname, a["name"])] = (g, part)
    return G


def do_timing(rig: Rig, src, reps: int, block: int, warm_rounds=3):
    torch = rig.torch
    timer = xc.Timer()
    ov = timer.measure_overhead()
    G = build_graphs(rig, src, SIZES)
    arms = [a["name"] for a in rig.arms]
    data = {}
    for sname, nb in SIZES:
        raw = {n: [] for n in arms}
        for r in range(-warm_rounds, reps):
            order = arms if (r + block) % 2 == 0 else arms[::-1]
            for n in order:
                t = timer.time_graph(G[(sname, n)][0])
                if r >= 0:
                    raw[n].append(t - ov)
        data[sname] = {"bytes": nb, "raw_net_us": raw}
        print(f"[xp1 B{block}] {sname}: control U4 median {statistics.median(raw['U4_N0_M0']):.2f} us", flush=True)
    ov2 = timer.measure_overhead()
    return {"overhead_us_before": ov, "overhead_us_after": ov2, "sizes": data, "reps": reps, "block": block}


def make_src(rig: Rig):
    torch = rig.torch
    nmax = max(nb for _, nb in SIZES)
    g = torch.Generator(device="cuda")
    g.manual_seed(20261031)
    return torch.randint(-2**31, 2**31 - 1, (nmax // 4,), dtype=torch.int32, device=rig.dev, generator=g)


def do_nsys(rig: Rig, src, out_dir: Path):
    torch = rig.torch
    timer = xc.Timer()
    timer.measure_overhead(10)
    want = {a: None for a in NSYS_ARMS}
    sizes = [s for s in SIZES if s[0] in NSYS_SIZES]
    G, sched = {}, []
    for sname, nb in sizes:
        for a in rig.arms:
            if (a["U"], a["N"], a["MIX"], a["TAG"]) in want:
                part = torch.zeros(rig.sms * 16, dtype=torch.int32, device=rig.dev)
                rig.launch(a, src, nb // 16, part)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    rig.launch(a, src, nb // 16, part)
                G[(sname, a["name"])] = (g, part, nb)
    keys = list(G.keys())
    for k in keys:                      # warm replays outside the profiled range
        timer.time_graph(G[k][0])
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for r in range(NSYS_REPS):
        order = keys if r % 2 == 0 else keys[::-1]
        for k in order:
            timer.flush_l2()
            G[k][0].replay()
            sched.append({"size": k[0], "arm": k[1], "bytes": G[k][2], "rep": r})
        torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    torch.cuda.synchronize()
    xc.dump(out_dir / "nsys_schedule.json", {"events": sched, "arms": {a["name"]: a for a in rig.arms if a["name"] in {k[1] for k in keys}}})


# ---------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["warm", "measure", "nsys", "gate-only"])
    ap.add_argument("--so", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--block", type=int, default=1)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--sass", default=None, help="gate-only: cuobjdump -sass text file")
    args = ap.parse_args()
    so = Path(args.so)
    try:
        if args.mode == "gate-only":
            arms = [{"U": u, "N": n, "MIX": m, "TAG": t} for u in (2, 4, 8) for (n, m, t) in
                    [(0, 0, 0), (0, 0, 1)] + [(n, mix, 0) for mix in (0, 1, 2, 3) for n in NS]]
            res = sass_gate(Path(args.sass).read_text(), arms)
            print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
            sys.exit(0 if res["pass"] else 3)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        rig = Rig(so)
        check_arms_static(rig)
        sg = sass_gate(xc.sass_text(so), rig.arms)       # the SASS of the .so that is actually loaded
        xc.dump(out / f"sass_gate_{args.mode}{args.block if args.mode == 'measure' else ''}.json", sg)
        if not sg["pass"]:
            fail("SASS gate: " + "; ".join(sg["errors"][:6]))
        print(f"[xp1] {len(rig.arms)} arms, SASS gate pass, SMs={rig.sms}", flush=True)
        src = make_src(rig)
        if args.mode == "warm":
            em = emulation_check(rig)
            print(f"[xp1] emulation ok {em}", flush=True)
            numerics_all(rig, src, out, "warm")
            print("[xp1] numerics ok (all arms x all sizes via graph; 5 adversarial patterns)", flush=True)
            t = do_timing(rig, src, reps=8, block=0, warm_rounds=1)
            xc.dump(out / "warm_timing.json", t)
            xc.dump(out / "arm_info.json", {"arms": rig.arms, "sms": rig.sms, "emulation": em})
            print("XP1 WARM OK", flush=True)
        elif args.mode == "measure":
            if (out / f"raw_B{args.block}.json").exists():
                fail(f"raw_B{args.block}.json exists: refusing to overwrite")
            numerics_all(rig, src, out, f"B{args.block}")        # per-arm numeric check in the SAME process as the timing
            t = do_timing(rig, src, reps=args.reps, block=args.block)
            t["arms"] = rig.arms
            t["so_md5"] = xc.md5_file(so)
            t["torch"] = rig.torch.__version__
            xc.dump(out / f"raw_B{args.block}.json", t)
            print(f"XP1 MEASURE B{args.block} OK", flush=True)
        else:
            do_nsys(rig, src, out)
            print("XP1 NSYS PASS OK", flush=True)
    except Gate as e:
        print(f"XP1 INVALID {e}", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
