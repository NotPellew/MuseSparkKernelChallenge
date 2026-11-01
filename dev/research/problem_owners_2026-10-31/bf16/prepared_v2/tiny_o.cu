// SPDX-License-Identifier: Apache-2.0
// Original bounded diagnostic source. No code from quarantined prepared_v1.
// Both consumers read identical BF16 row-major W[8192,1024], x[m,1024].
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "tiny_o_abi.h"

namespace {
constexpr int N = 8192, K = 1024, ROWS_PER_CTA = 64;

__device__ __forceinline__ uint32_t pair_bits(const uint16_t* p) {
  // Scalar BF16 reads also support a two-byte-aligned contiguous x view.
  return uint32_t(p[0]) | (uint32_t(p[1]) << 16);
}
__device__ __forceinline__ uint4 vec8(const uint16_t* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ float bf16_at(uint32_t word, int half) {
  return __uint_as_float(((word >> (16 * half)) & 0xffffu) << 16);
}
__device__ __forceinline__ float fma32(float a, float b, float c) {
  float v;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(v) : "f"(a), "f"(b), "f"(c));
  return v;
}
__device__ __forceinline__ void store_bf16(uint16_t* p, float value) {
  *reinterpret_cast<__nv_bfloat16*>(p) = __float2bfloat16_rn(value);
}
}

// Four warps / CTA, sixteen output rows per warp. No split K or workspace.
// PTX mma.m16n8k16 BF16 fragment maps: NVIDIA PTX ISA 9.7.16.5.8.
extern "C" __global__ void bf16_tiny_o_mma_raw(
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ x,
    uint16_t* __restrict__ out, int m) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int group = lane >> 2, tid = lane & 3;
  const int row0 = blockIdx.x * ROWS_PER_CTA + warp * 16 + group;
  const int token_base = blockIdx.y * 8;
  float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
  // Four packed A registers: rows group,group+8,group,group+8;
  // k pairs 2*tid,2*tid,2*tid+8,2*tid+8 respectively.
#pragma unroll 1
  for (int k0 = 0; k0 < K; k0 += 16) {
    const int col = k0 + tid * 2;
    const uint32_t a0 = pair_bits(w + row0 * K + col);
    const uint32_t a1 = pair_bits(w + (row0 + 8) * K + col);
    const uint32_t a2 = pair_bits(w + row0 * K + col + 8);
    const uint32_t a3 = pair_bits(w + (row0 + 8) * K + col + 8);
    const int token = token_base + group;
    const uint32_t b0 = token < m ? pair_bits(x + token * K + col) : 0u;
    const uint32_t b1 = token < m ? pair_bits(x + token * K + col + 8) : 0u;
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  const int out_token = token_base + tid * 2;
  if (out_token < m) {
    store_bf16(out + out_token * N + row0, c0);
    store_bf16(out + out_token * N + row0 + 8, c2);
  }
  if (out_token + 1 < m) {
    store_bf16(out + (out_token + 1) * N + row0, c1);
    store_bf16(out + (out_token + 1) * N + row0 + 8, c3);
  }
}

// Eight warps / CTA, eight rows per warp. Four 256-column iterations;
// 16-byte aligned vector loads, exact BF16 expansion, FP32 FMA/reduction.
extern "C" __global__ void bf16_tiny_o_simt_raw(
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ x,
    uint16_t* __restrict__ out, int /*m*/) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float accum[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
#pragma unroll
  for (int k0 = 0; k0 < K; k0 += 256) {
    const int col = k0 + lane * 8;
    const uint4 xv = vec8(x + col);
    const uint32_t xx[4] = {xv.x,xv.y,xv.z,xv.w};
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int row = blockIdx.x * ROWS_PER_CTA + warp * 8 + r;
      const uint4 wv = vec8(w + row * K + col);
      const uint32_t ww[4] = {wv.x,wv.y,wv.z,wv.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        accum[r] = fma32(bf16_at(ww[j],0), bf16_at(xx[j],0), accum[r]);
        accum[r] = fma32(bf16_at(ww[j],1), bf16_at(xx[j],1), accum[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    float sum = accum[r];
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1)
      sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) {
      const int row = blockIdx.x * ROWS_PER_CTA + warp * 8 + r;
      store_bf16(out + row, sum);
    }
  }
}

extern "C" int tiny_o_resolve(int mode, int m, TinyODescriptor* d) {
  if (!d || m < 1 || m > 9 || mode < 0 || mode > 1 || (mode == 1 && m != 1))
    return int(cudaErrorInvalidValue);
  d->mode = mode; d->m = m; d->grid_x = N / ROWS_PER_CTA;
  d->grid_y = mode == 0 ? (m + 7) / 8 : 1;
  d->block_x = mode == 0 ? 128 : 256; d->smem_bytes = 0;
  d->kernel = mode == 0 ? reinterpret_cast<const void*>(bf16_tiny_o_mma_raw)
                        : reinterpret_cast<const void*>(bf16_tiny_o_simt_raw);
  d->symbol = mode == 0 ? "bf16_tiny_o_mma_raw" : "bf16_tiny_o_simt_raw";
  return 0;
}
extern "C" int tiny_o_attributes(const TinyODescriptor* d, int* binary_version,
                                int* ptx_version, int* regs, uint64_t* local_bytes) {
  cudaFuncAttributes a;
  const cudaError_t e = cudaFuncGetAttributes(&a, d->kernel);
  if (e != cudaSuccess) return int(e);
  *binary_version = a.binaryVersion; *ptx_version = a.ptxVersion;
  *regs = a.numRegs; *local_bytes = a.localSizeBytes;
  return 0;
}
extern "C" int tiny_o_launch(const TinyODescriptor* d, uint64_t w, uint64_t x,
                            uint64_t out, uint64_t stream) {
  if (!w || !x || !out || w % 16 || out % 2 || x % (d->mode == 1 ? 16 : 2))
    return int(cudaErrorInvalidValue);
  // Do not clear and ignore a preexisting asynchronous launch error.
  const cudaError_t previous = cudaGetLastError();
  if (previous != cudaSuccess) return int(previous);
  auto wp = reinterpret_cast<const uint16_t*>(w);
  auto xp = reinterpret_cast<const uint16_t*>(x);
  auto op = reinterpret_cast<uint16_t*>(out);
  int m = d->m;
  void* args[] = {&wp,&xp,&op,&m};
  return int(cudaLaunchKernel(d->kernel, dim3(d->grid_x,d->grid_y,1),
                             dim3(d->block_x,1,1), args, 0,
                             reinterpret_cast<cudaStream_t>(stream)));
}
