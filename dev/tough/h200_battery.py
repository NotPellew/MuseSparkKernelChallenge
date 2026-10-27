"""Standalone H200 battery for the bf16_tough track (run on a rented H200/H100, judge image if possible).

    python dev/tough/h200_battery.py all            # everything below, ~10 min, unattended
    python dev/tough/h200_battery.py sweep          # 1. check-2 replica (frozen table + harvest) + judge-style per-shape table
    python dev/tough/h200_battery.py fullsweep      # 1b. the check-1 full in-prepare sweep (TMA producer configs)
    python dev/tough/h200_battery.py topo           # 2. cluster occupancy S=1..16 x smem, CTA->SM placement of cluster launches
    python dev/tough/h200_battery.py stream         # 3. wstream streaming line: bytes/time vs #CTAs, ring depth, evict-first
    python dev/tough/h200_battery.py tail           # 4. split-K tail: same bytes, S=1 vs S=2..16 (DSMEM) vs Triton semaphore/atomics
    python dev/tough/h200_battery.py diag           # 5a. o m1: Triton vs wstream TMA vs wstream LDGSTS (run under ncu)
    python dev/tough/h200_battery.py ncu            # 5. prints ncu command lines for the kernels worth profiling
    python dev/tough/h200_battery.py prec           # 6. cuBLAS precision: addmm / mm(W^T) / F.linear error + kernel names, m 33..256

Needs reference.py (repo root) and cand_wstream_tune.py (this dir). Inputs come from reference.generate_*.
Everything is timed like the judge: CUDA-graph replay, L2 flushed (512 MB read) before each replay, median.
Items needing Hopper-only debugging that are NOT implemented here: W4 (wgmma/TMA weight-stationary GEMM for
BF16 m>=128) -- prototype it interactively on the rental; this script gives the cuBLAS numbers to beat.
"""
from __future__ import annotations

import importlib.util
import math
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import reference  # noqa: E402

SCORED = [(1, "decode 1"), (16, "decode 16"), (32, "decode 32"), (8, "verify 1"), (128, "verify 16"), (256, "verify 32")]
LAYERS = ("qkv_gate", "o", "pooler", "unpooler", "router")
_FLUSH = None


def load_cand(tune=True, harvest=False, name="cand_wstream_v2.py"):
    spec = importlib.util.spec_from_file_location("cand", os.path.join(HERE, name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.TUNE = tune
    mod.HARVEST = harvest
    return mod


def flush():
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device="cuda")
    _FLUSH.sum()


def gtime(fn, reps=25):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        flush()
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ev)


# ---------------------------------------------------------------- 1. sweep + judge-style table

def baseline_state(weights):
    st = {k: v.contiguous() for k, v in weights.items()}
    r = weights["router"]
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    return st


def baseline_fn(data, st):
    x, layer = data["x"], data["config"]["layer"]
    if layer != "router":
        return F.linear(x, st[layer][: data["config"]["n"]])
    if x.shape[0] <= 8:
        return F.linear(x.float(), st["router"])
    acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
    return acc


def item_sweep(full=False):
    cand = load_cand(tune=full, harvest=not full)
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    t0 = time.time()
    state = cand.prepare({k: v.clone() for k, v in weights.items()})
    print(f"[sweep] prepare {time.time() - t0:.1f}s")
    bst = baseline_state(weights)
    empty = gtime(lambda: torch.zeros(1, device="cuda").add_(1))
    print(f"[judge-like] empty graph {empty:.2f} us (subtracted)")
    loads = {}
    for m, load in SCORED:
        for layer in LAYERS:
            data = reference.generate_input(m, layer, seed=11 + m)
            out = cand.kernel_fn(data, state)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, out, weights)
            tb = gtime(lambda: baseline_fn(data, bst)) - empty
            tc = gtime(lambda: cand.kernel_fn(data, state)) - empty
            bucket = next(b for b in cand.M_BUCKETS if m <= b)
            ch = cand._fmt(state["table"].get((layer, bucket), ("?",)))
            loads.setdefault(load, []).append((tb, tc))
            print(f"{load:<10} {layer:<9} m={m:<4} base {tb:6.2f} ours {tc:6.2f} {tb / tc:5.3f}x  {ch:<28} "
                  f"{'ok' if ok else 'FAIL ' + msg}")
    sp = [sum(b for b, _ in v) / sum(c for _, c in v) for v in loads.values()]
    print("[judge-like] load speedups " + " ".join(f"{k}:{s:.3f}" for k, s in zip(loads, sp))
          + f"  geo={math.exp(sum(map(math.log, sp)) / len(sp)):.3f}")
    return cand, state


# ---------------------------------------------------------------- 2. topology

TOPO_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
__global__ void where_kernel(int* out, int spin) {
  extern __shared__ unsigned char sm[];
  uint32_t smid, rank, cid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  asm volatile("mov.u32 %0, %%clusterid.x;" : "=r"(cid));
  if (threadIdx.x == 0) {
    out[blockIdx.x * 3 + 0] = (int)smid; out[blockIdx.x * 3 + 1] = (int)rank; out[blockIdx.x * 3 + 2] = (int)cid;
    sm[0] = 1;
    long long t0 = clock64(); while (clock64() - t0 < spin) {}
  }
}
int64_t where_launch(int64_t out, int64_t ctas, int64_t S, int64_t smem, int64_t spin) {
  cudaFuncSetAttribute(where_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(where_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)ctas); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = (size_t)smem;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)where_kernel, &cfg);
  if (e != cudaSuccess || n < 1) { cudaGetLastError(); return e != cudaSuccess ? -(int64_t)e : 0; }
  e = cudaLaunchKernelEx(&cfg, where_kernel, (int*)out, (int)spin);
  if (e != cudaSuccess) { cudaGetLastError(); return -(int64_t)e; }
  return n;
}
"""


def item_topo(cand=None):
    from torch.utils.cpp_extension import load_inline

    cc = torch.cuda.get_device_capability()
    arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
    mod = load_inline("okc_topo", "int64_t where_launch(int64_t out, int64_t ctas, int64_t S, int64_t smem, int64_t spin);",
                      cuda_sources=TOPO_SRC, functions=["where_launch"],
                      extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"])
    p = torch.cuda.get_device_properties(0)
    print(f"[topo] {p.name} SMs={p.multi_processor_count} smem/SM={p.shared_memory_per_multiprocessor} "
          f"optin/block={p.shared_memory_per_block_optin}")
    for smem in (16 << 10, 64 << 10, 100 << 10, 116 << 10, 200 << 10):
        row = []
        for S in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16):
            out = torch.zeros(S * 3, dtype=torch.int32, device="cuda")
            n = mod.where_launch(out.data_ptr(), S, S, smem, 1000)
            torch.cuda.synchronize()
            row.append(f"S{S}:{n}")
        print(f"[topo] max active clusters smem={smem >> 10}KB " + " ".join(row))
    # GPC sizes: launch S=2 clusters filling the GPU with 1 CTA/SM; group SMs by cluster co-location
    for S, smem in ((8, 116 << 10), (8, 64 << 10), (16, 116 << 10), (4, 64 << 10)):
        ctas = 128 if S != 4 else 256
        out = torch.zeros(ctas * 3, dtype=torch.int32, device="cuda")
        n = mod.where_launch(out.data_ptr(), ctas, S, smem, 200000)
        torch.cuda.synchronize()
        if n < 1:
            print(f"[topo] S={S} smem={smem >> 10}KB: cannot launch ({n})")
            continue
        o = out.view(-1, 3).cpu().tolist()
        sms = [r[0] for r in o]
        dup = len(sms) - len(set(sms))
        per_cluster = {}
        for smid, rank, cid in o:
            per_cluster.setdefault(cid, set()).add(smid)
        shared = sum(1 for v in per_cluster.values() if len(v) < S)
        print(f"[topo] S={S} smem={smem >> 10}KB {ctas} CTAs: max_active={n} distinct SMs={len(set(sms))} "
              f"(CTAs sharing an SM: {dup}); clusters with 2 CTAs on one SM: {shared}")


# ---------------------------------------------------------------- 3. streaming line

def item_stream(cand=None):
    cand = cand or load_cand(tune=False)
    cand._set_smem_caps()
    cand._ws_build()
    empty = gtime(lambda: torch.zeros(1, device="cuda").add_(1))
    print(f"[stream] flags: e=evict-first l=x by LDGSTS gN=W+x by N LDGSTS producer warps (else TMA bulk)")
    print(f"[stream] empty graph {empty:.2f} us; net = t - empty; TB/s = W bytes / net")
    for n, k in ((8192, 4096), (8192, 1024), (2304, 8192), (1024, 4096)):
        w = (torch.randn(n, k, device="cuda") / math.sqrt(k)).to(torch.bfloat16)
        wp = cand._ws_pack(w)
        x = torch.randn(16, k, device="cuda").to(torch.bfloat16)
        mb = n * k * 2 / 1e6
        rows = []
        for bn, s in ((64, 1), (128, 1), (32, 1), (128, 2), (256, 4), (64, 2), (16, 8), (64, 8), (144, 8), (128, 7)):
            if n % bn or (n // bn) * s > 264:
                continue
            for kbs in (4, 8, 16):
                for nst_frac in (1.0, 0.5):
                    rb = bn // 16
                    wk = max(1, min(8 // rb, kbs))
                    nst = 1
                    while cand._ws_smem((16, bn, s, kbs, nst + 1, wk, 1, cand.WS_ONE_PER_SM), 16, k, False) <= cand.WS_SMEM_MAX:
                        nst += 1
                    nst = max(1, int(nst * nst_frac))
                    for ev in (1, 9, 0x11, 0x21, 0x31):
                        cfg = (16, bn, s, kbs, nst, wk, ev, cand.WS_ONE_PER_SM if (n // bn) * s <= 132 else 0)
                        try:
                            if not cand._ws_fits(cfg, 16, n, k, False):
                                continue
                            t = gtime(lambda: cand._ws_run(cfg, x, wp, n, False), 15) - empty
                            rows.append((t, cfg))
                        except Exception as e:  # noqa: BLE001
                            print(f"[stream] ERR {cfg}: {e}")
        rows.sort(key=lambda r: r[0])
        print(f"[stream] W {n}x{k} ({mb:.1f} MB), m=16: " + " ".join(
            f"{t:.2f}us/{mb / t:.2f}TBs:{cand._fmt(('ws', c))}" for t, c in rows[:8]))
        print(f"[stream]   worst: " + " ".join(f"{t:.2f}:{cand._fmt(('ws', c))}" for t, c in rows[-3:]))


# ---------------------------------------------------------------- 4. split-K tail

def item_tail(cand=None):
    cand = cand or load_cand(tune=False)
    cand._set_smem_caps()
    cand._ws_build()
    empty = gtime(lambda: torch.zeros(1, device="cuda").add_(1))
    n, k = 1024, 4096  # unpooler slice: 8.4 MB
    w = (torch.randn(n, k, device="cuda") / math.sqrt(k)).to(torch.bfloat16)
    wp = cand._ws_pack(w)
    for m in (1, 8):
        x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
        rows = []
        for bn, s in ((16, 1), (16, 2), (32, 4), (64, 8), (128, 16), (16, 4), (32, 8), (64, 16), (16, 8)):
            rb = bn // 16
            cfg = (8, bn, s, 8, 4, max(1, 8 // rb), 1, cand.WS_ONE_PER_SM)
            try:
                if not cand._ws_fits(cfg, m, n, k, False):
                    rows.append(f"{bn}x{s}:occ")
                    continue
                t = gtime(lambda: cand._ws_run(cfg, x, wp, n, False)) - empty
                rows.append(f"{bn}x{s}({(n // bn) * s}cta):{t:.2f}")
            except Exception as e:  # noqa: BLE001
                rows.append(f"{bn}x{s}:ERR {str(e)[:40]}")
        st = {"ws": torch.empty(64 * 2**20 // 4, device="cuda"), "cnt": torch.zeros(1 << 16, dtype=torch.int32, device="cuda")}
        for split in (4, 8):
            c = (64, 16, 256, split, 4, 4, 0, 0)
            try:
                t = gtime(lambda: cand._skinny(x, w, None, c, st, torch.bfloat16)) - empty
                rows.append(f"triton-sem s{split}:{t:.2f}")
            except Exception as e:  # noqa: BLE001
                rows.append(f"triton-sem s{split}:ERR {type(e).__name__}")
        t = gtime(lambda: F.linear(x, w)) - empty
        rows.append(f"cublas:{t:.2f}")
        print(f"[tail] N=1024 K=4096 m={m}: " + " ".join(rows))


def item_diag(cand=None):
    """o m1 (16.8 MB) with the same 64-row tile and no cluster: Triton (LDGSTS, 4 warps) vs wstream TMA producer vs
    wstream 8 LDGSTS producer warps. Check 1 measured +2.8 us for the TMA variant. Run under ncu to see why:
    ncu --set full -k regex:'wstream|_skinny' -c 9 python dev/tough/h200_battery.py diag"""
    cand = cand or load_cand(tune=False)
    cand._set_smem_caps()
    cand._ws_build()
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    w = weights["o"].contiguous()
    wp = cand._ws_pack(w)
    x = reference.generate_input(1, "o", seed=1)["x"]
    st = {"ws": torch.empty(64 * 2**20 // 4, device="cuda"), "cnt": torch.zeros(1 << 16, dtype=torch.int32, device="cuda")}
    one = cand.WS_ONE_PER_SM
    runs = [("triton T64/16/256/s1/st4e", lambda: cand._skinny(x, w, None, (64, 16, 256, 1, 4, 4, 1, 0), st, torch.bfloat16)),
            ("ws TMA W64x1k8n8w2e", lambda: cand._ws_run((8, 64, 1, 8, 8, 2, 1, one), x, wp, 8192, False)),
            ("ws LDGSTS8 W64x1k8n8w2eg8", lambda: cand._ws_run((8, 64, 1, 8, 8, 2, 0x31, one), x, wp, 8192, False)),
            ("ws LDGSTS4 W64x1k8n8w2eg4", lambda: cand._ws_run((8, 64, 1, 8, 8, 2, 0x21, one), x, wp, 8192, False)),
            ("cublas", lambda: F.linear(x, w))]
    # cold-L2 replays also evict the kernel's instructions: a second launch in the same graph on a *different* (cold)
    # weight runs with a warm icache, so t(x2) - t(x1) approximates the kernel without instruction-fetch misses
    w2 = (weights["o"].float() * 0.5).to(torch.bfloat16).contiguous()
    wp2 = cand._ws_pack(w2)
    runs += [("triton x2 (2nd: warm icache)", lambda: (cand._skinny(x, w, None, (64, 16, 256, 1, 4, 4, 1, 0), st, torch.bfloat16),
                                                       cand._skinny(x, w2, None, (64, 16, 256, 1, 4, 4, 1, 0), st, torch.bfloat16))),
             ("ws TMA x2 (2nd: warm icache)", lambda: (cand._ws_run((8, 64, 1, 8, 8, 2, 1, one), x, wp, 8192, False),
                                                       cand._ws_run((8, 64, 1, 8, 8, 2, 1, one), x, wp2, 8192, False)))]
    empty = gtime(lambda: torch.zeros(1, device="cuda").add_(1))
    ok = []
    for name, fn in runs:
        try:
            print(f"[diag] o m1 {name:<28} {gtime(fn) - empty:6.2f} us over empty graph")
            ok.append(fn)
        except Exception as e:  # noqa: BLE001
            print(f"[diag] o m1 {name:<28} ERR {type(e).__name__}: {str(e)[:80]}")
            torch.cuda.synchronize()
    for fn in ok:  # a few plain launches for ncu to catch
        for _ in range(3):
            fn()
    torch.cuda.synchronize()


def item_ncu():
    print("""[ncu] suggested (after `python dev/tough/h200_battery.py sweep` picks winners; edit configs as needed):
ncu --set full -k regex:wstream_kernel -c 6 python dev/tough/h200_battery.py stream
ncu --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_bytes.sum,dram__bytes_read.sum,\
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct \
-k regex:'nvjet|wstream' python dev/tough/h200_battery.py sweep
# nvjet pooler m128: compare lts__t_bytes.sum (L2->SM) vs dram__bytes_read.sum to confirm the L2->SM-bound diagnosis""")


def item_prec():
    """Which cuBLAS(Lt) kernel (split-K? BF16 reduce?) each W5-lite path picks per m, and its error vs a BF16-rounded
    FP64 reference (FP32 accumulate ~2.3e-4; BF16 split-K reduction ~4e-3). cand_best's PREC_GUARD acts on the same metric."""
    from torch.profiler import ProfilerActivity, profile
    w = reference.generate_weights(reference.WEIGHTS_SEED)
    zb = torch.zeros(8192, dtype=torch.bfloat16, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(4242)
    for layer in ("pooler", "qkv_gate", "unpooler"):
        W = w[layer]
        Wt = W.t().contiguous()
        x = torch.randn((256, W.shape[1]), generator=g, device="cuda").to(torch.bfloat16)
        ref = (x.double() @ W.double().T).to(torch.bfloat16).double()
        paths = {"addmm": lambda xx: torch.addmm(zb[:W.shape[0]], xx, W.T), "cublas_t": lambda xx: torch.mm(xx, Wt),
                 "F.linear": lambda xx: F.linear(xx, W)}
        for m in (33, 40, 48, 56, 64, 65, 80, 96, 100, 112, 127, 128, 129, 160, 192, 200, 224, 255, 256):
            row = []
            for name, f in paths.items():
                f(x[:m])
                torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    o = f(x[:m])
                    torch.cuda.synchronize()
                ks = [e.name for e in prof.events() if e.device_type.name == "CUDA"]
                e = float((o.double() - ref[:m]).norm() / ref[:m].norm())
                row.append(f"{name} {e:.1e} [{' + '.join(k[:48] for k in ks)}]")
            print(f"[prec] {layer} m{m}: " + " | ".join(row), flush=True)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    print(f"[battery] {torch.cuda.get_device_name()} torch {torch.__version__}")
    cand = None
    if what in ("sweep", "all"):
        cand, _ = item_sweep()
    if what == "fullsweep":
        cand, _ = item_sweep(full=True)
    if what in ("topo", "all"):
        item_topo(cand)
    if what in ("stream", "all"):
        item_stream(cand)
    if what in ("tail", "all"):
        item_tail(cand)
    if what in ("diag", "all"):
        item_diag(cand)
    if what in ("ncu", "all"):
        item_ncu()
    if what in ("prec", "all"):
        item_prec()


if __name__ == "__main__":
    main()
