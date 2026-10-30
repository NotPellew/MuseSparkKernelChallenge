#!/usr/bin/env python3
"""stack10 skew job, check 4: the MoE dynamic shared memory of the TINY2 and MID builds (V1z). H200 job, exit codes below.

  python3 smem10.py [--out DIR] [--cand PATH]

Two independent measurements; the expected value is 147,328 B (V1z's probe: 214,912 -> 147,328) for BOTH moe_fused<false> and
moe_fused<true> in BOTH builds:

 (1) cudaFuncGetAttributes. The candidate's cuda source is rebuilt in a SECOND copy of the module (the service copy and its cached
     builds are untouched) with one extra extern "C" function appended after okc_run; the copy gets one extra define
     (-DOKC_SMEMQ=1, unused by the source) so it builds under its own module name. The function returns okc_smem_bytes() (the
     module's own smem query, the value okc_run launches with), sets MaxDynamicSharedMemorySize on both instantiations exactly as
     okc_run does, and reads cudaFuncGetAttributes back (maxDynamicSharedSizeBytes, static sharedSizeBytes, regs, local bytes).
 (2) The real launch: torch.profiler (CUPTI) over one eager kernel_fn call of the service copy at T = 4 (TINY, info), 5, 8 (TINY2),
     9, 16 (MID), 17 (main, info); the moe_fused kernel record's "shared memory" must equal 147,328 + the kernel's static smem.
     Only moe_fused<false> launches at T <= 16 (OKC_BIGM 64); (1) is what covers <true>.

Exit 0 = both match. Exit 2 = a MISMATCH (STOP: the shell job stops, nothing else runs). Exit 4 = a measurement could not be made
(build / symbol / profiler unavailable) and nothing mismatched: the shell job continues but cannot end in ALL OK.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "h200"))
EXPECT = 147328
BUILDS = {"TINY2": ("MOE_TINY2_DEFINES", (5, 8)), "MID": ("MOE_MID_DEFINES", (9, 16))}
INFO_T = {4: "TINY (info)", 17: "main (info)"}

QUERY_SRC = r'''
extern "C" __attribute__((visibility("default"))) int okc_smemq(long long* o) {
  for (int i = 0; i < 32; ++i) o[i] = -1;
  o[0] = (long long)okc_smem_bytes();
  const int sm = (int)o[0];
  const cudaError_t s0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
  const cudaError_t s1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
  o[1] = (long long)s0; o[2] = (long long)s1;
  cudaFuncAttributes a0 = {}, a1 = {};
  const cudaError_t g0 = cudaFuncGetAttributes(&a0, okc::moe_fused<false>);
  const cudaError_t g1 = cudaFuncGetAttributes(&a1, okc::moe_fused<true>);
  o[3] = (long long)g0; o[4] = a0.maxDynamicSharedSizeBytes; o[5] = a0.sharedSizeBytes; o[6] = a0.numRegs; o[7] = a0.localSizeBytes;
  o[8] = (long long)g1; o[9] = a1.maxDynamicSharedSizeBytes; o[10] = a1.sharedSizeBytes; o[11] = a1.numRegs; o[12] = a1.localSizeBytes;
  int dev = 0, optin = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  o[13] = optin;
  return 0;
}
'''


def query_build(qmod, attr):
    """Build the query copy of one MoE build and call okc_smemq. Returns a dict of the read-back values."""
    defs = tuple(getattr(qmod, attr)) + tuple(qmod._MA_SFX) + ("-DOKC_SMEMQ=1",)
    ext = qmod._ma_ext(defs)
    lib = ctypes.CDLL(ext.__file__)
    fn = lib.okc_smemq
    fn.argtypes = [ctypes.POINTER(ctypes.c_longlong)]
    fn.restype = ctypes.c_int
    return ext.__file__, fn


def read_build(fn):
    buf = (ctypes.c_longlong * 32)()
    fn(buf)
    v = list(buf)
    return {"okc_smem_bytes": v[0], "set_false": v[1], "set_true": v[2],
            "false": {"err": v[3], "max_dyn": v[4], "static": v[5], "regs": v[6], "local": v[7]},
            "true": {"err": v[8], "max_dyn": v[9], "static": v[10], "regs": v[11], "local": v[12]}, "optin": v[13]}


def launched(prof_dir, fn_call):
    import torch
    from torch.profiler import ProfilerActivity, profile
    path = Path(prof_dir) / "trace.json"
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn_call()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))
    ev = json.loads(path.read_text()).get("traceEvents", [])
    return [{"name": e["name"], "smem": e.get("args", {}).get("shared memory"), "grid": e.get("args", {}).get("grid"),
             "block": e.get("args", {}).get("block")} for e in ev if e.get("cat") == "kernel" and "moe_fused" in e.get("name", "")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "h200/results/s10_skew/smem"))
    ap.add_argument("--cand", default=str(REPO / "problems/decode_layer/stack/stack10/cand_stack10.py"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import tempfile
    import torch
    import replica_core as rc
    prob = rc.Problem("muse_decode_layer")
    weights = prob.ref.generate_weights(prob.ref.WEIGHTS_SEED)
    side = rc.Side("smem_svc", Path(args.cand), "s10smem_svc", prob, weights, rc.sandbox_dir("okc_smem10_"), clone_weights=False)
    print(f"[smem] service copy prepared in {side.prepare_s:.1f} s, _MA_SFX {tuple(side.mod._MA_SFX)}", flush=True)
    mismatch, unverified = [], []
    report = {"expect": EXPECT, "query": {}, "launch": {}}

    # (1) cudaFuncGetAttributes through a second module copy with the appended query function (both builds built in parallel)
    try:
        qmod = rc.load_module(Path(args.cand), "s10smem_q", rc.sandbox_dir("okc_smem10q_"))
        qmod._MA_SFX = side.mod._MA_SFX
        qmod.MOE_CUDA_SRC = qmod.MOE_CUDA_SRC + "\n" + QUERY_SRC
        with ThreadPoolExecutor(2) as ex:
            futs = {k: ex.submit(query_build, qmod, a) for k, (a, _) in BUILDS.items()}
            for k, f in futs.items():
                try:
                    so, fn = f.result()
                    vals = read_build(fn)
                    report["query"][k] = vals
                    print(f"[smem] query {k}: {so.split('/')[-1][:60]}...", flush=True)
                    for inst in ("false", "true"):
                        a = vals[inst]
                        print(f"[smem] query {k} moe_fused<{inst}>: okc_smem_bytes {vals['okc_smem_bytes']} B, set err {vals['set_' + inst]}, "
                              f"get err {a['err']}, maxDynamicSharedSizeBytes {a['max_dyn']} B, static {a['static']} B, regs {a['regs']}, "
                              f"local {a['local']} B (opt-in limit {vals['optin']} B)", flush=True)
                        if a["err"] != 0 or vals["set_" + inst] != 0:
                            unverified.append(f"{k} <{inst}>: CUDA error set {vals['set_' + inst]} get {a['err']}")
                        elif a["max_dyn"] != EXPECT:
                            mismatch.append(f"{k} <{inst}>: maxDynamicSharedSizeBytes {a['max_dyn']} != {EXPECT}")
                    if vals["okc_smem_bytes"] != EXPECT:
                        mismatch.append(f"{k}: okc_smem_bytes {vals['okc_smem_bytes']} != {EXPECT}")
                except Exception as e:   # noqa: BLE001
                    unverified.append(f"{k}: query build / call failed: {type(e).__name__}: {str(e)[:300]}")
                    print(f"[smem] query {k} FAILED: {type(e).__name__}: {str(e)[:600]}", flush=True)
    except Exception as e:   # noqa: BLE001
        unverified.append(f"query copy: {type(e).__name__}: {str(e)[:300]}")
        print(f"[smem] query copy FAILED: {type(e).__name__}: {str(e)[:600]}", flush=True)

    # (2) the real launch (the service copy), eager, through CUPTI
    static_false = 0
    for k in report["query"]:
        static_false = max(static_false, report["query"][k]["false"]["static"])
    for T in sorted([t for _, (_, ts) in BUILDS.items() for t in ts] + list(INFO_T)):
        data = prob.ref.generate_input(batch=T, ctx=8000, layer="sliding", seed=11, q_len=1, spread="fixed", dist="soft", page=1,
                                       local_start=0)
        side.call(rc.clone_data(data))
        torch.cuda.synchronize()
        static = rc.clone_data(data)
        try:
            with tempfile.TemporaryDirectory() as d:
                recs = launched(d, lambda: side.call(static))
        except Exception as e:   # noqa: BLE001
            unverified.append(f"T {T}: profiler failed: {type(e).__name__}: {str(e)[:200]}")
            print(f"[smem] launch T={T}: profiler FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
            continue
        report["launch"][T] = recs
        build = INFO_T.get(T) or ("TINY2" if T <= 8 else "MID")
        for r in recs:
            print(f"[smem] launch T={T:2d} ({build}): {r['name'][:60]} shared memory {r['smem']} B, grid {r['grid']}, block {r['block']}", flush=True)
        if T in INFO_T:
            continue
        if not recs or recs[0]["smem"] is None:
            unverified.append(f"T {T}: no moe_fused kernel record with a shared-memory field")
        elif any(int(r["smem"]) not in (EXPECT, EXPECT + static_false) for r in recs):
            mismatch.append(f"T {T} ({build}): launched shared memory {[r['smem'] for r in recs]} != {EXPECT} (+ static {static_false})")
    (out / "smem.json").write_text(json.dumps(report, indent=1, default=str))
    if mismatch:
        print("SMEM MISMATCH (STOP): " + " | ".join(mismatch), flush=True)
        sys.exit(2)
    if unverified:
        print("SMEM UNVERIFIED (no mismatch seen): " + " | ".join(unverified), flush=True)
        sys.exit(4)
    print(f"SMEM OK: {EXPECT} B on moe_fused<false> and <true> in TINY2 and MID (attributes) and at every launch T 5, 8, 9, 16", flush=True)


if __name__ == "__main__":
    main()
