#!/usr/bin/env python3
"""XP3 driver: is hardware-compressible VMM memory available and GRANTED on this GPU, and does it change the cold-stream
time of byte-identical data (see XP3_PREREG.md)? GPU modes run on the H200 only.

  --mode probe    seconds: device attributes, granularity, ordinary + compressible allocation, GRANTED type read back,
                  mapping round-trip. exit 0 = granted (continue), 10 = informative STOP (unsupported / not granted),
                  3 = infrastructure failure.
  --mode warm     throwaway process: gates (SASS of the pinned XP1 reader, byte equality, per-buffer checksums) + short timing
  --mode measure  clean CUDA-graph timing (cold L2 primary; warm-L2 pass labelled WARM), --block 1|2
  --mode nsys     separate profiled pass (run under `nsys profile`)
Reader = the pinned XP1 stream kernel (U4/U8, N=0, MIX 0), launched unchanged on a raw device pointer. The only difference
between arms is WHICH allocation the pointer comes from. Fail-stop, no reroll.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "xp1_alu_headroom"))
import xp_common as xc  # noqa: E402
import xp1_ref as ref  # noqa: E402
import xp1_run as x1  # noqa: E402  (pinned, unedited)

SIZES = [("o_bf16", 16777216), ("qkv_bf16", 37748736), ("pooler_bf16", 67108864)]
NMAX = 67108864
DATASETS = ["zeros", "random", "judge_bf16"]
READERS = [4, 8]                       # U of the XP1 N=0 / MIX 0 reader
KINDS = ["O1", "O2", "C"]              # ordinary, ordinary (A/A twin, own allocation), compressible
NSYS_REPS = 8
COMP_GENERIC = 1


class Stop(Exception):
    pass


class Raw:
    def __init__(self, ptr):
        self.ptr = int(ptr)

    def data_ptr(self):
        return self.ptr


class Vmm:
    def __init__(self, so):
        self.lib = ctypes.CDLL(str(so))
        L = self.lib
        L.xp3_query.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_longlong)]
        L.xp3_alloc.argtypes = [ctypes.c_longlong, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_ulonglong),
                                ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_int),
                                ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_int)]
        L.xp3_free.argtypes = [ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_longlong]
        L.xp3_copy.argtypes = [ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_longlong]
        L.xp3_errname.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]

    def err(self, code):
        b = ctypes.create_string_buffer(64)
        self.lib.xp3_errname(int(code), b, 64)
        return b.value.decode()

    def query(self, dev=0):
        out = (ctypes.c_longlong * 8)()
        rc = self.lib.xp3_query(dev, out)
        return rc, list(out)

    def alloc(self, size, compress, dev=0):
        ptr, h, gr, rd, st = (ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_int(), ctypes.c_longlong(), ctypes.c_int())
        rc = self.lib.xp3_alloc(size, int(compress), dev, ctypes.byref(ptr), ctypes.byref(h), ctypes.byref(gr),
                                ctypes.byref(rd), ctypes.byref(st))
        return {"rc": rc, "err": self.err(rc) if rc else "OK", "stage": st.value, "ptr": ptr.value, "handle": h.value,
                "granted": gr.value, "rounded": rd.value, "requested_compress": int(compress)}

    def free(self, b):
        return self.lib.xp3_free(b["ptr"], b["handle"], b["rounded"])

    def copy(self, dst_ptr, src_ptr, n):
        rc = self.lib.xp3_copy(dst_ptr, src_ptr, n)
        if rc:
            raise RuntimeError(f"xp3_copy rc={rc} {self.err(rc)}")


# ------------------------------------------------------------------------------------------------------ probe
def probe(vmm, out: Path):
    import torch
    torch.zeros(1, device="cuda")                       # make torch's primary context current
    rec = {"mode": "probe"}
    rc, q = vmm.query(0)
    rec["query_rc"] = rc
    rec["query"] = {"vmm_supported": q[0], "generic_compression_supported": q[1], "gran_min_ordinary": q[2],
                    "gran_rec_ordinary": q[3], "gran_min_compressible": q[4], "gran_rec_compressible": q[5]}
    rec["device"] = torch.cuda.get_device_name(0)
    verdict, reason = None, ""
    if rc:
        xc.dump(out / "probe.json", rec)
        raise RuntimeError(f"xp3_query rc={rc} (no libcuda / no current context)")
    if q[0] != 1:
        verdict, reason = "STOP", f"NOT_SUPPORTED: VMM attribute = {q[0]}"
    elif q[1] != 1:
        verdict, reason = "STOP", f"NOT_SUPPORTED: GENERIC_COMPRESSION_SUPPORTED attribute = {q[1]}"
    ordinary = vmm.alloc(NMAX, 0)
    rec["alloc_ordinary"] = ordinary
    if ordinary["rc"]:
        xc.dump(out / "probe.json", rec)
        raise RuntimeError(f"ordinary VMM allocation failed: {ordinary['err']} at stage {ordinary['stage']}")
    if verdict is None:
        comp = vmm.alloc(NMAX, 1)
        rec["alloc_compressible"] = comp
        if comp["rc"]:
            verdict, reason = "STOP", f"ALLOC_FAILED: cuMemCreate/map stage {comp['stage']} -> {comp['err']}"
        elif comp["granted"] != COMP_GENERIC:
            verdict, reason = "STOP", f"NOT_GRANTED: requested COMP_GENERIC(1), driver granted compressionType={comp['granted']}"
        else:
            # mapping round-trip on the compressible buffer: written pattern must read back identically
            src = torch.randint(0, 256, (NMAX,), dtype=torch.uint8, device="cuda")
            back = torch.empty(NMAX, dtype=torch.uint8, device="cuda")
            vmm.copy(comp["ptr"], src.data_ptr(), NMAX)
            vmm.copy(back.data_ptr(), comp["ptr"], NMAX)
            ok = bool(torch.equal(src, back))
            rec["roundtrip_ok"] = ok
            if not ok:
                xc.dump(out / "probe.json", rec)
                raise RuntimeError("compressible mapping round-trip mismatch")
            verdict = "GRANTED"
        if comp["rc"] == 0:
            vmm.free(comp)
    vmm.free(ordinary)
    rec["verdict"], rec["reason"] = verdict or "GRANTED", reason
    xc.dump(out / "probe.json", rec)
    return rec


# ------------------------------------------------------------------------------------------------------ setup
def judge_pooler_bytes():
    """The judge's own generator (reference.py generate_weights), pooler layer = 4096x8192 BF16 = 67,108,864 bytes."""
    import torch
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("xp3_judge_reference", ROOT / "reference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    w = mod.generate_weights(mod.WEIGHTS_SEED)["pooler"]
    assert tuple(w.shape) == (4096, 8192) and w.dtype == torch.bfloat16
    return w.contiguous().view(torch.uint8).flatten().clone(), int(mod.WEIGHTS_SEED)


class Env:
    def __init__(self, so1, so3, with_buffers=True):
        import torch
        self.torch = torch
        self.rig = x1.Rig(Path(so1))
        x1.check_arms_static(self.rig)
        sg = x1.sass_gate(xc.sass_text(Path(so1)), self.rig.arms)
        self.sass_gate = sg
        if not sg["pass"]:
            raise Stop("SASS gate of the pinned XP1 reader: " + "; ".join(sg["errors"][:4]))
        self.arm = {u: next(a for a in self.rig.arms if (a["U"], a["N"], a["MIX"], a["TAG"]) == (u, 0, 0, 0)) for u in READERS}
        self.vmm = Vmm(so3)
        self.bufs, self.data = {}, {}
        if with_buffers:
            self._setup()

    def _setup(self):
        torch, vmm = self.torch, self.vmm
        g = torch.Generator(device="cuda")
        g.manual_seed(20261031)
        jb, seed = judge_pooler_bytes()
        self.judge_seed = seed
        self.data = {"zeros": torch.zeros(NMAX, dtype=torch.uint8, device="cuda"),
                     "random": torch.randint(0, 256, (NMAX,), dtype=torch.uint8, device="cuda", generator=g),
                     "judge_bf16": jb}
        tmp = torch.empty(NMAX, dtype=torch.uint8, device="cuda")
        self.byte_checks = []
        for ds in DATASETS:
            for kind in KINDS:
                b = vmm.alloc(NMAX, 1 if kind == "C" else 0)
                if b["rc"]:
                    raise Stop(f"allocation {ds}/{kind} failed: {b['err']} (stage {b['stage']})")
                if kind == "C" and b["granted"] != COMP_GENERIC:
                    raise Stop(f"allocation {ds}/C granted compressionType {b['granted']} != 1")
                if kind != "C" and b["granted"] != 0:
                    raise Stop(f"ordinary allocation {ds}/{kind} unexpectedly granted compressionType {b['granted']}")
                vmm.copy(b["ptr"], self.data[ds].data_ptr(), NMAX)
                vmm.copy(tmp.data_ptr(), b["ptr"], NMAX)
                same = bool(torch.equal(tmp, self.data[ds]))
                self.byte_checks.append({"dataset": ds, "kind": kind, "bytes_identical": same, "granted": b["granted"],
                                         "rounded": b["rounded"]})
                if not same:
                    raise Stop(f"byte mismatch after copy into {ds}/{kind}")
                self.bufs[(ds, kind)] = b

    def close(self):
        for b in self.bufs.values():
            self.vmm.free(b)
        self.bufs = {}

    def graph(self, ds, kind, u, nb):
        torch, rig = self.torch, self.rig
        part = torch.zeros(rig.sms * 16, dtype=torch.int32, device="cuda")
        raw = Raw(self.bufs[(ds, kind)]["ptr"])
        rig.launch(self.arm[u], raw, nb // 16, part)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            rig.launch(self.arm[u], raw, nb // 16, part)
        return g, part


def numerics(env: Env, out: Path, tag: str):
    """every (dataset, size, reader, allocation) through its captured graph: checksum vs the torch reference on the source bytes."""
    torch = env.torch
    rows, errs = [], []
    for ds in DATASETS:
        for sname, nb in SIZES:
            want = ref.t_checksum(0, 0, env.data[ds][:nb].view(torch.int32))
            for u in READERS:
                for kind in KINDS:
                    g, part = env.graph(ds, kind, u, nb)
                    part.zero_()
                    g.replay()
                    torch.cuda.synchronize()
                    got = ref.xor_fold(part[: env.arm[u]["grid"]])
                    rows.append({"ds": ds, "size": sname, "U": u, "kind": kind, "ok": got == want})
                    if got != want:
                        errs.append(f"{ds}/{sname}/U{u}/{kind}: {got:#x} != {want:#x}")
                    del g
    xc.dump(out / f"numerics_{tag}.json", {"rows": rows, "errors": errs, "byte_checks": env.byte_checks})
    if errs:
        raise Stop("NUMERICS: " + "; ".join(errs[:6]))


def timing(env: Env, reps: int, block: int, warm_reps: int, warm_rounds=3):
    torch = env.torch
    timer = xc.Timer()
    ov = timer.measure_overhead()
    cells = {}
    for ds in DATASETS:
        for sname, nb in SIZES:
            G = {f"U{u}_{k}": env.graph(ds, k, u, nb) for u in READERS for k in KINDS}
            names = list(G)
            cold = {n: [] for n in names}
            for r in range(-warm_rounds, reps):
                order = names if (r + block) % 2 == 0 else names[::-1]
                for n in order:
                    t = timer.time_graph(G[n][0])
                    if r >= 0:
                        cold[n].append(t - ov)
            warm = {n: [] for n in names}
            a, b = timer.ev
            for r in range(-2, warm_reps):
                order = names if (r + block) % 2 == 0 else names[::-1]
                for n in order:                      # NO flush: L2 state is whatever the previous replays left (WARM diagnostic)
                    a.record()
                    G[n][0].replay()
                    b.record()
                    torch.cuda.synchronize()
                    if r >= 0:
                        warm[n].append(a.elapsed_time(b) * 1e3 - ov)
            cells[f"{ds}/{sname}"] = {"bytes": nb, "cold_net_us": cold, "warm_net_us": warm}
            print(f"[xp3 B{block}] {ds}/{sname}: U4 O1 cold {statistics.median(cold['U4_O1']):.2f} us, C {statistics.median(cold['U4_C']):.2f} us",
                  flush=True)
            del G
    return {"overhead_us_before": ov, "overhead_us_after": timer.measure_overhead(), "cells": cells, "reps": reps,
            "warm_reps": warm_reps, "block": block}


def do_nsys(env: Env, out: Path):
    torch = env.torch
    timer = xc.Timer()
    timer.measure_overhead(10)
    keys, G = [], {}
    nb = dict(SIZES)["pooler_bf16"]
    for ds in ("zeros", "judge_bf16"):
        for kind in ("O1", "C"):
            G[(ds, kind)] = env.graph(ds, kind, 4, nb)[0]
            keys.append((ds, kind))
    for k in keys:
        timer.time_graph(G[k])
    sched = []
    torch.cuda.profiler.start()
    for r in range(NSYS_REPS):
        for k in (keys if r % 2 == 0 else keys[::-1]):
            timer.flush_l2()
            G[k].replay()
            sched.append({"dataset": k[0], "kind": k[1], "bytes": nb, "rep": r, "arm": "U4_N0_M0"})
        torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    xc.dump(out / "nsys_schedule.json", {"events": sched})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["probe", "warm", "measure", "nsys"])
    ap.add_argument("--so1", required=True, help="xp1.so built from the pinned xp1_kernels.cu")
    ap.add_argument("--so3", required=True, help="xp3_vmm.so")
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=int, default=1)
    ap.add_argument("--reps", type=int, default=100)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        if args.mode == "probe":
            import torch
            torch.zeros(1, device="cuda")
            rec = probe(Vmm(args.so3), out)
            print(f"XP3 PROBE {rec['verdict']} {rec['reason']}", flush=True)
            sys.exit(0 if rec["verdict"] == "GRANTED" else 10)
        env = Env(args.so1, args.so3)
        try:
            xc.dump(out / f"sass_gate_{args.mode}{args.block if args.mode == 'measure' else ''}.json", env.sass_gate)
            if args.mode == "warm":
                numerics(env, out, "warm")
                t = timing(env, reps=8, block=0, warm_reps=6, warm_rounds=1)
                xc.dump(out / "warm_timing.json", t)
                print("XP3 WARM OK", flush=True)
            elif args.mode == "measure":
                if (out / f"raw_B{args.block}.json").exists():
                    raise Stop(f"raw_B{args.block}.json exists: refusing to overwrite")
                numerics(env, out, f"B{args.block}")
                t = timing(env, reps=args.reps, block=args.block, warm_reps=40)
                t["reader_arms"] = {str(u): env.arm[u] for u in READERS}
                t["xp1_so_md5"] = xc.md5_file(Path(args.so1))
                t["judge_seed"] = env.judge_seed
                xc.dump(out / f"raw_B{args.block}.json", t)
                print(f"XP3 MEASURE B{args.block} OK", flush=True)
            else:
                do_nsys(env, out)
                print("XP3 NSYS PASS OK", flush=True)
        finally:
            env.close()
    except Stop as e:
        print(f"XP3 INVALID {e}", flush=True)
        sys.exit(3)
    except RuntimeError as e:
        print(f"XP3 INVALID infrastructure: {e}", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
