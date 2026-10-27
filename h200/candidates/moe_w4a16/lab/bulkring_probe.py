#!/usr/bin/env python3
"""H200 lab probe for the MoE "weight ring" hypothesis (research S1 / BACKLOG L12 bulk part). Measurement only.

Question: our W4A16 GEMMs stream 22-480 MB of expert weights at 1.9-3.0 TB/s, and the C5 smscale lab showed DRAM
time and SM time ADD (t = bytes/4.4 TB/s + b/N_SM) instead of overlapping. Would a producer-warp
cp.async.bulk (TMA 1D) ring into shared memory, guarded by mbarriers, (a) reach >= 4.0 TB/s from 1-2 CTAs/SM, and
(b) keep that rate while consumer warps do dequant-like ALU work on every 16 B, i.e. overlap memory and compute?
The same consumer work is also timed behind a register double-buffer (what our reg-ring kernels do) and with no
copy at all (consumer-only time), so overlap = how far t_both sits above max(t_mem, t_comp).

Modes (one load_inline extension, pure CUDA, no torch headers):
  bulk    1 producer warp (lane 0) + 8 consumer warps; S stages x C bytes; per stage: wait empty -> expect_tx ->
          cp.async.bulk global->smem (complete_tx on the full barrier); consumers wait full -> ld.shared.v4 ->
          WORK -> one arrive per warp on empty.
  nocopy  same kernel, the producer arrives on the full barrier without copying (consumer + sync cost only).
  reg     8 warps, every thread holds P x 16 B of the current chunk and P x 16 B of the next one in registers
          (1-chunk-ahead double buffer), then WORK on the current chunk.
WORK = W iterations of 4 dependent-ish integer ops per 16 B per lane. At 4.3 TB/s an SM gets ~1 x 16 B per clock,
so W=4 ~ 16 ops / 16 B ~ 12% issue, W=8 ~ 25% (about our exact dequant + scale), W=16 ~ 50%.

Timing: each config is one CUDA graph with one kernel; [512 MB flush, replay] x reps under CUPTI (kernel span only,
cold L2, as the judge starts every replay), median. Sizes 48 / 160 / 480 MB ~ our K1 at bs1 / bs16 / bs256.

Output: one line per config, then `METRICS_JSON {...}` with the decision numbers and a verdict line:
  S1_GO if best bulk pure read >= 4.0 TB/s at 480 MB with <= 2 CTAs/SM, AND bulk W=8 at 480 MB is within 15% of
  max(t_mem, t_comp) (overlap holds), AND reg W=8 is >= 15% slower than bulk W=8 (the ring fixes something the
  register ring does not). Otherwise S1_NO_GO (the gap is not bytes in flight) or S1_WEAK (in between).

usage: python bulkring_probe.py [--sizes 48,160,480] [--reps 7] [--quick] [--budget 150]
exit 3 if the GPU is older than sm_90 (no cp.async.bulk).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "dev" / "h200_lab"))

CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>

#define DEV __device__ __forceinline__
#define MAXS 16
#define NCW 8                 // consumer warps

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEV void mbar_init(uint32_t a, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(count) : "memory");
}
DEV void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n"
               "WAIT_%=:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
               "@!p bra WAIT_%=;\n}" :: "r"(a), "r"(parity) : "memory");
}
DEV void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
DEV void mbar_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar) : "memory");
}
DEV uint4 ldg_stream(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

// dequant-like integer work on one 16 B item: W iterations x 4 ops, two dependency chains
template <int W>
DEV uint32_t work16(uint4 v, uint32_t acc) {
  uint32_t a = v.x, b = v.y, c = v.z, d = v.w;
#pragma unroll
  for (int j = 0; j < W; ++j) {
    a = __byte_perm(a, b, 0x6420) ^ (c >> 4);
    b = b * 0x9E3779B1u + d;
    c = __funnelshift_l(c, a, 5);
    d ^= b;
  }
  return acc + (a ^ b ^ c ^ d);
}

// bulk ring: warp 0 lane 0 produces, warps 1..NCW consume. Chunk range per CTA is contiguous (expert-like stream).
template <int W, bool COPY>
__global__ void __launch_bounds__(32 * (NCW + 1)) k_bulk(const uint8_t* __restrict__ src, long long nchunks,
                                                        int C, int S, uint32_t* __restrict__ sink) {
  extern __shared__ __align__(128) uint8_t ring[];
  __shared__ __align__(8) uint64_t full[MAXS], empty[MAXS];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(smem_u32(&full[s]), 1); mbar_init(smem_u32(&empty[s]), NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const long long c0 = nchunks * blockIdx.x / gridDim.x, c1 = nchunks * (blockIdx.x + 1) / gridDim.x;
  const long long n = c1 - c0;
  if (warp == 0) {
    if (lane == 0) {
      for (long long i = 0; i < n; ++i) {
        const int s = (int)(i % S);
        if (i >= S) mbar_wait(smem_u32(&empty[s]), (uint32_t)(((i / S) - 1) & 1));
        if (COPY) {
          mbar_expect_tx(smem_u32(&full[s]), (uint32_t)C);
          bulk_g2s(smem_u32(ring + (size_t)s * C), src + (size_t)(c0 + i) * C, (uint32_t)C, smem_u32(&full[s]));
        } else {
          mbar_arrive(smem_u32(&full[s]));
        }
      }
    }
    return;
  }
  const int t = threadIdx.x - 32;                 // 0 .. 32*NCW-1
  const int items = C / 16;                       // 16 B items per chunk
  uint32_t acc = 0;
  for (long long i = 0; i < n; ++i) {
    const int s = (int)(i % S);
    mbar_wait(smem_u32(&full[s]), (uint32_t)((i / S) & 1));
    const uint4* st = reinterpret_cast<const uint4*>(ring + (size_t)s * C);
    for (int k = t; k < items; k += 32 * NCW) acc = work16<W>(st[k], acc);
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_u32(&empty[s]));
  }
  if (acc == 0x12345678u) sink[blockIdx.x] = acc;  // keeps the work alive, practically never stores
}

// register double buffer: chunk = P x 16 B x 256 threads; next chunk's loads are issued before this chunk's work
template <int W, int P>
__global__ void __launch_bounds__(256) k_reg(const uint4* __restrict__ src, long long nchunks,
                                            uint32_t* __restrict__ sink) {
  const long long c0 = nchunks * blockIdx.x / gridDim.x, c1 = nchunks * (blockIdx.x + 1) / gridDim.x;
  const int t = threadIdx.x;
  uint4 cur[P], nxt[P];
  uint32_t acc = 0;
  if (c0 < c1) {
#pragma unroll
    for (int k = 0; k < P; ++k) cur[k] = ldg_stream(src + (size_t)c0 * (P * 256) + k * 256 + t);
  }
  for (long long c = c0; c < c1; ++c) {
    if (c + 1 < c1) {
#pragma unroll
      for (int k = 0; k < P; ++k) nxt[k] = ldg_stream(src + (size_t)(c + 1) * (P * 256) + k * 256 + t);
    }
#pragma unroll
    for (int k = 0; k < P; ++k) acc = work16<W>(cur[k], acc);
#pragma unroll
    for (int k = 0; k < P; ++k) cur[k] = nxt[k];
  }
  if (acc == 0x12345678u) sink[blockIdx.x] = acc;
}

template <int W, bool COPY>
static int launch_bulk_t(const void* src, long long nbytes, int C, int S, int grid, uint32_t* sink, cudaStream_t st) {
  const size_t smem = (size_t)C * S;
  cudaError_t e = cudaFuncSetAttribute(k_bulk<W, COPY>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (e != cudaSuccess) { cudaGetLastError(); return 100 + (int)e; }
  k_bulk<W, COPY><<<grid, 32 * (NCW + 1), smem, st>>>((const uint8_t*)src, nbytes / C, C, S, sink);
  e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 200 + (int)e;
}

template <int W, int P>
static int launch_reg_t(const void* src, long long nbytes, int grid, uint32_t* sink, cudaStream_t st) {
  k_reg<W, P><<<grid, 256, 0, st>>>((const uint4*)src, nbytes / (P * 256 * 16), sink);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 200 + (int)e;
}

#define WSWITCH(W, CALL) \
  switch (W) { case 0: { constexpr int WW = 0; return CALL; } case 4: { constexpr int WW = 4; return CALL; } \
               case 8: { constexpr int WW = 8; return CALL; } case 16: { constexpr int WW = 16; return CALL; } \
               default: return 1; }

int64_t bulk_launch(int64_t src, int64_t nbytes, int64_t C, int64_t S, int64_t grid, int64_t W, int64_t copy,
                    int64_t sink, int64_t stream) {
  if (S < 1 || S > MAXS || C % (16 * 32 * NCW) != 0 || nbytes % C != 0) return 2;
  cudaStream_t st = (cudaStream_t)stream;
  if (copy) { WSWITCH(W, (launch_bulk_t<WW, true>((const void*)src, nbytes, (int)C, (int)S, (int)grid, (uint32_t*)sink, st))) }
  WSWITCH(W, (launch_bulk_t<WW, false>((const void*)src, nbytes, (int)C, (int)S, (int)grid, (uint32_t*)sink, st)))
}

int64_t reg_launch(int64_t src, int64_t nbytes, int64_t P, int64_t grid, int64_t W, int64_t sink, int64_t stream) {
  if (nbytes % (P * 256 * 16) != 0) return 2;
  cudaStream_t st = (cudaStream_t)stream;
  if (P == 1) { WSWITCH(W, (launch_reg_t<WW, 1>((const void*)src, nbytes, (int)grid, (uint32_t*)sink, st))) }
  if (P == 2) { WSWITCH(W, (launch_reg_t<WW, 2>((const void*)src, nbytes, (int)grid, (uint32_t*)sink, st))) }
  if (P == 4) { WSWITCH(W, (launch_reg_t<WW, 4>((const void*)src, nbytes, (int)grid, (uint32_t*)sink, st))) }
  return 3;
}
"""

CPP_SRC = r"""
#include <cstdint>
int64_t bulk_launch(int64_t src, int64_t nbytes, int64_t C, int64_t S, int64_t grid, int64_t W, int64_t copy,
                    int64_t sink, int64_t stream);
int64_t reg_launch(int64_t src, int64_t nbytes, int64_t P, int64_t grid, int64_t W, int64_t sink, int64_t stream);
"""


def build(torch):
    from torch.utils.cpp_extension import load_inline
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    h = hashlib.sha1((CUDA_SRC + CPP_SRC + arch).encode()).hexdigest()[:10]
    bdir = os.path.join(tempfile.gettempdir(), f"h200lab_bulkring_{h}")
    os.makedirs(bdir, exist_ok=True)
    saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    t0 = time.time()
    try:
        m = load_inline(name=f"h200lab_bulkring_{h}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                        functions=["bulk_launch", "reg_launch"], build_directory=bdir,
                        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                        extra_cflags=["-O3"], verbose=False)
    finally:
        if saved is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = saved
    return m, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="48,160,480", help="MB read per kernel")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--quick", action="store_true", help="small sweep (local smoke test)")
    ap.add_argument("--budget", type=float, default=150.0, help="seconds; later configs are skipped")
    a = ap.parse_args()
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        print("bulkring_probe: needs sm_90+ (cp.async.bulk)")
        return 3
    import labutil as LU
    t_start = time.time()
    print(LU.gpu_line(), flush=True)
    m, bs = build(torch)
    print(f"build {bs:.1f}s", flush=True)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    sizes = [int(s) for s in a.sizes.split(",")]
    big = max(sizes) << 20
    buf = torch.randint(0, 2**31 - 1, (big // 4,), dtype=torch.int32, device="cuda")
    sink = torch.zeros(sms * 8, dtype=torch.int32, device="cuda")

    def mk_bulk(nb, C, S, cps, W, copy):
        def f():
            rc = m.bulk_launch(buf.data_ptr(), nb, C, S, sms * cps, W, int(copy), sink.data_ptr(),
                               torch.cuda.current_stream().cuda_stream)
            if rc:
                raise RuntimeError(f"bulk rc={rc}")
        return f

    def mk_reg(nb, P, cps, W):
        def f():
            rc = m.reg_launch(buf.data_ptr(), nb, P, sms * cps, W, sink.data_ptr(), torch.cuda.current_stream().cuda_stream)
            if rc:
                raise RuntimeError(f"reg rc={rc}")
        return f

    # (C bytes, S stages, CTAs/SM): ring bytes per SM = C*S*cps <= ~200 KB
    if a.quick:
        bulk_cfgs = [(8192, 4, 1), (16384, 4, 1), (16384, 2, 2)]
        reg_cfgs = [(2, 2), (4, 1)]
        works = (0, 8)
    else:
        bulk_cfgs = [(8192, 2, 1), (8192, 4, 1), (8192, 8, 1), (16384, 4, 1), (16384, 8, 1), (32768, 4, 1),
                     (32768, 6, 1), (8192, 4, 2), (16384, 2, 2), (16384, 4, 2), (32768, 2, 2)]
        reg_cfgs = [(1, 2), (2, 2), (2, 3), (4, 1), (4, 2)]   # (P, CTAs/SM): in flight P*4KB*cps (x2 double buffer)
        works = (0, 4, 8, 16)
    smem_max = getattr(torch.cuda.get_device_properties(0), "shared_memory_per_block_optin", 232448)
    rows, res = [], {}
    deadline = t_start + a.budget

    def run_batch(items):
        graphs, keys = [], []
        for key, fn in items:
            try:
                graphs.append(LU.capture(fn))
                keys.append(key)
            except Exception as e:  # noqa: BLE001
                print(f"skip {key}: {type(e).__name__}: {str(e)[:120]}", flush=True)
        if not graphs:
            return
        out = LU.cupti_batch(graphs, reps=a.reps)
        for key, r in zip(keys, out):
            res[key] = r["span"]
        del graphs

    for mb in sizes:
        if time.time() > deadline:
            print(f"budget hit before {mb} MB", flush=True)
            break
        nb = mb << 20
        items = []
        for C, S, cps in bulk_cfgs:
            if C * S > smem_max - 1024 or nb % C:
                continue
            for W in works:
                items.append((("bulk", mb, C, S, cps, W), mk_bulk(nb, C, S, cps, W, True)))
                if W:
                    items.append((("nocopy", mb, C, S, cps, W), mk_bulk(nb, C, S, cps, W, False)))
        for P, cps in reg_cfgs:
            if nb % (P * 4096):
                continue
            for W in works:
                items.append((("reg", mb, P, cps, W), mk_reg(nb, P, cps, W)))
        run_batch(items)
        for key in [k for k, _ in items if k in res]:
            t = res[key]
            tb = (mb << 20) / (t * 1e-6) / 1e12 if t else None
            if key[0] == "reg":
                _, _, P, cps, W = key
                cfg = f"reg P{P} cps{cps} inflight/SM={P * 4 * cps * 2}KB W{W}"
            else:
                _, _, C, S, cps, W = key
                cfg = f"{key[0]} C{C >> 10}K S{S} cps{cps} ring/SM={C * S * cps >> 10}KB W{W}"
            line = f"{mb}MB {cfg}: {LU.f1(t)} us {LU.f1(tb)} TB/s"
            rows.append(line)
            print(line, flush=True)

    # decision numbers at the biggest size reached
    mbs = sorted({k[1] for k in res})
    summary = {"build_s": round(bs, 1), "sms": sms, "sizes_mb": mbs}
    if mbs:
        mb = mbs[-1]
        nbm = mb << 20

        def tbs(t):
            return round(nbm / (t * 1e-6) / 1e12, 3) if t else None

        def best(pred):
            c = [(v, k) for k, v in res.items() if v and k[1] == mb and pred(k)]
            return min(c) if c else (None, None)

        t_b0, k_b0 = best(lambda k: k[0] == "bulk" and k[-1] == 0 and k[4] <= 2)
        t_r0, k_r0 = best(lambda k: k[0] == "reg" and k[-1] == 0)
        summary.update(mb=mb, bulk_read_tbs=tbs(t_b0), bulk_read_cfg=str(k_b0), reg_read_tbs=tbs(t_r0),
                       reg_read_cfg=str(k_r0))
        for W in [w for w in works if w]:
            t_bw, k_bw = best(lambda k, W=W: k[0] == "bulk" and k[-1] == W)
            t_rw, k_rw = best(lambda k, W=W: k[0] == "reg" and k[-1] == W)
            t_cw = res.get(("nocopy",) + tuple(k_bw[1:])) if k_bw else None
            t_mem = res.get(k_bw[:-1] + (0,)) if k_bw else None
            ov = None
            if t_bw and t_cw and t_mem:
                ov = round(t_bw / max(t_mem, t_cw), 3)  # 1.0 = perfect overlap, (t_mem+t_cw)/max = no overlap
            summary[f"W{W}"] = dict(bulk_us=t_bw and round(t_bw, 1), bulk_tbs=tbs(t_bw), bulk_cfg=str(k_bw),
                                    consumer_only_us=t_cw and round(t_cw, 1), mem_only_us=t_mem and round(t_mem, 1),
                                    bulk_over_max=ov, reg_us=t_rw and round(t_rw, 1), reg_tbs=tbs(t_rw),
                                    reg_cfg=str(k_rw), reg_over_bulk=round(t_rw / t_bw, 3) if t_bw and t_rw else None)
        w8 = summary.get("W8", {})
        go_bw = (summary.get("bulk_read_tbs") or 0) >= 4.0
        go_ov = (w8.get("bulk_over_max") or 9) <= 1.15
        go_vs = (w8.get("reg_over_bulk") or 0) >= 1.15
        weak = (summary.get("bulk_read_tbs") or 0) >= 3.6 and (w8.get("bulk_over_max") or 9) <= 1.3
        summary["verdict"] = "S1_GO" if (go_bw and go_ov and go_vs) else ("S1_WEAK" if weak else "S1_NO_GO")
        print(f"VERDICT {summary['verdict']} (read {summary.get('bulk_read_tbs')} TB/s bulk vs "
              f"{summary.get('reg_read_tbs')} reg; W8 bulk/max(mem,comp)={w8.get('bulk_over_max')} "
              f"reg/bulk={w8.get('reg_over_bulk')})", flush=True)
    print("METRICS_JSON " + json.dumps(summary), flush=True)
    print(f"total {time.time() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
