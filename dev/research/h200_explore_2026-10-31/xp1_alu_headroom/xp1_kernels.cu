// XP1 kernels: how many integer ALU ops per streamed 32-bit word hide under a cold-L2 HBM weight stream?
//
// Pure CUDA (no torch). Built by xp_common.build() into a plain .so (ctypes), or by preflight_local.sh into a cubin.
// sm_90a only. One streaming kernel family alu_stream<U, N, MIX, TAG>:
//   U   = independent 16-byte loads kept in flight per thread per loop iteration (software "staging depth")
//   N   = chained integer ops applied to EACH of the 4 words of every loaded 16-byte vector (dequant-like work)
//   MIX = which op mix (0 = prmt/xor/rotate/mul cycle, 1 = prmt/xor/rotate/add cycle (no multiplier), 2 = imad only x*x+K)
//   TAG = 0 normal, 1 = byte-identical renamed twin (the A/A control: own symbol, own graph)
// Each CTA writes ONE partial (XOR of every final word it saw) to part[blockIdx.x]: no atomics, no memset node in the
// graph, deterministic, and exactly reproducible by xp1_ref.py. The XOR over partials is done outside the timed graph.
//
// Nothing here changes what the data means: it is a synthetic stream + ALU load, never a candidate path.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <vector>

namespace xp1 {

constexpr int kThreads = 512;
__device__ constexpr uint32_t kBf[4] = {0x3F813F81u, 0x3F7F3F7Fu, 0x3F823F82u, 0x3F7E3F7Eu};   // bf16 1+2^-7, 1-2^-8, 1+2^-6, 1-2^-7 (both halves)

__device__ __forceinline__ int4 ldg_nc(const int4* p) {
  int4 v;
  asm("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

// ---- the op steps (documented CUDA intrinsics only: __byte_perm, __funnelshift_l) ----
__device__ constexpr uint32_t kSel[4] = {0x6420u, 0x7531u, 0x5274u, 0x4163u};   // every nibble < 8: no sign-replicate mode
__host__ __device__ constexpr uint32_t kC(int i) { return 0x9E3779B1u * (uint32_t)(2 * i + 1) + 0x7F4A7C15u; }
__host__ __device__ constexpr int kRot(int i) { return 1 + (i * 5) % 31; }

template <int MIX, int I>
__device__ __forceinline__ uint32_t step(uint32_t x) {
  constexpr uint32_t K = kC(I);
  if constexpr (MIX == 0) {
    if constexpr ((I & 3) == 0) return __byte_perm(x, K, kSel[(I >> 2) & 3]);
    else if constexpr ((I & 3) == 1) return x ^ K;
    else if constexpr ((I & 3) == 2) return __funnelshift_l(x, x, kRot(I));
    else return x * (K | 1u);
  } else if constexpr (MIX == 1) {                       // prmt / xor / rot / add: no multiplier
    if constexpr ((I & 3) == 0) return __byte_perm(x, K, kSel[(I >> 2) & 3]);
    else if constexpr ((I & 3) == 1) return x ^ K;
    else if constexpr ((I & 3) == 2) return x + K;
    else return __funnelshift_l(x, x, kRot(I));
  } else if constexpr (MIX == 2) {                       // integer multiply-add only
    return x * x + K;
  } else {                                               // MIX 3: packed bf16x2 multiply by a constant near 1.0 (x pre-sanitised)
    const uint32_t c = kBf[I & 3];
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&x);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&c);
    const __nv_bfloat162 r = __hmul2(a, b);
    return *reinterpret_cast<const uint32_t*>(&r);
  }
}

// MIX 3 only: clear both sign bits, force exponent 0x7F -> each half in [1,2): finite, normal, never NaN/Inf/denormal along the chain
__device__ __forceinline__ uint32_t sanitize(uint32_t x) { return (x & 0x007F007Fu) | 0x3F803F80u; }

template <int MIX, int N, int I = 0>
__device__ __forceinline__ uint32_t chain_(uint32_t x) {
  if constexpr (I >= N) return x;
  else return chain_<MIX, N, I + 1>(step<MIX, I>(x));
}
template <int MIX, int N>
__device__ __forceinline__ uint32_t chain(uint32_t x) {
  if constexpr (MIX == 3 && N > 0) return chain_<MIX, N>(sanitize(x));
  else return chain_<MIX, N>(x);
}

template <int U, int N, int MIX, int TAG>
__global__ void __launch_bounds__(kThreads) alu_stream(const int4* __restrict__ p, long long n16,
                                                       uint32_t* __restrict__ part) {
  const long long st = (long long)gridDim.x * blockDim.x;
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t acc = 0u + (uint32_t)(TAG * 0);                // TAG only changes the symbol, never the math
  for (; i < n16; i += st * U) {
    int4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const long long j = i + (long long)u * st;
      if (j < n16) v[u] = ldg_nc(p + j);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const long long j = i + (long long)u * st;
      if (j < n16) {
        acc ^= chain<MIX, N>((uint32_t)v[u].x) ^ chain<MIX, N>((uint32_t)v[u].y) ^
               chain<MIX, N>((uint32_t)v[u].z) ^ chain<MIX, N>((uint32_t)v[u].w);
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, o);
  __shared__ uint32_t sm[kThreads / 32];
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t r = 0;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) r ^= sm[w];
    part[blockIdx.x] = r;
  }
}

// ---- single-step check kernel: validates the numpy emulation of exactly the step() functions above ----
template <int MIX>
__global__ void opcheck_k(const uint32_t* __restrict__ in, uint32_t* __restrict__ out, int n) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  uint32_t x = in[t];
  if (MIX == 3) x = sanitize(x);
  uint32_t* o = out + (size_t)MIX * 8 * n;
  o[0 * n + t] = step<MIX, 0>(x);  o[1 * n + t] = step<MIX, 1>(x);
  o[2 * n + t] = step<MIX, 2>(x);  o[3 * n + t] = step<MIX, 3>(x);
  o[4 * n + t] = step<MIX, 4>(x);  o[5 * n + t] = step<MIX, 5>(x);
  o[6 * n + t] = step<MIX, 6>(x);  o[7 * n + t] = step<MIX, 7>(x);
}

// ---- arm registry ----
struct Arm {
  int U, N, MIX, TAG;
  const void* fn;
  void (*launch)(const int4*, long long, uint32_t*, int, cudaStream_t);
};

template <int U, int N, int MIX, int TAG>
void launch_t(const int4* p, long long n16, uint32_t* part, int grid, cudaStream_t s) {
  alu_stream<U, N, MIX, TAG><<<grid, kThreads, 0, s>>>(p, n16, part);
}

static std::vector<Arm>& arms() {
  static std::vector<Arm> a;
  return a;
}

template <int U, int N, int MIX, int TAG>
void add() {
  arms().push_back(Arm{U, N, MIX, TAG, (const void*)alu_stream<U, N, MIX, TAG>, &launch_t<U, N, MIX, TAG>});
}

template <int U, int MIX>
void add_ladder() {
  // every N ends on a multiply/add (or, N = 9, a prmt): a trailing xor-with-constant on all 4 words cancels under the
  // final 4-way XOR and the compiler removes it (seen at N = 2 in the first SASS look), which would break the op count
  add<U, 4, MIX, 0>();  add<U, 8, MIX, 0>();  add<U, 9, MIX, 0>();  add<U, 12, MIX, 0>();
  add<U, 16, MIX, 0>(); add<U, 20, MIX, 0>(); add<U, 28, MIX, 0>();
}

template <int U>
void add_u() {
  add<U, 0, 0, 0>();      // control (N = 0)
  add<U, 0, 0, 1>();      // A/A twin: renamed symbol, same math
  add_ladder<U, 0>();
  add_ladder<U, 1>();
  add_ladder<U, 2>();
  add_ladder<U, 3>();
}

static void init() {
  if (!arms().empty()) return;
  add_u<2>();
  add_u<4>();
  add_u<8>();
}

}  // namespace xp1

extern "C" {

int xp1_num_arms() {
  xp1::init();
  return (int)xp1::arms().size();
}

// out[0..7] = U, N, MIX, TAG, regs, occupancy (CTAs/SM at 512 threads), static smem bytes, local (spill) bytes
int xp1_arm_info(int idx, int* out) {
  xp1::init();
  if (idx < 0 || idx >= (int)xp1::arms().size()) return 1;
  const xp1::Arm& a = xp1::arms()[idx];
  cudaFuncAttributes fa;
  if (cudaFuncGetAttributes(&fa, a.fn) != cudaSuccess) return 2;
  int occ = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, a.fn, xp1::kThreads, 0) != cudaSuccess) return 3;
  out[0] = a.U; out[1] = a.N; out[2] = a.MIX; out[3] = a.TAG;
  out[4] = fa.numRegs; out[5] = occ; out[6] = (int)fa.sharedSizeBytes; out[7] = (int)fa.localSizeBytes;
  return 0;
}

int xp1_launch(int idx, const void* p, long long n16, void* part, int grid, void* stream) {
  xp1::init();
  if (idx < 0 || idx >= (int)xp1::arms().size()) return 1;
  xp1::arms()[idx].launch((const int4*)p, n16, (uint32_t*)part, grid, (cudaStream_t)stream);
  return (int)cudaGetLastError();
}

int xp1_opcheck(const void* in, void* out, int n, void* stream) {
  const int blocks = (n + 255) / 256;
  xp1::opcheck_k<0><<<blocks, 256, 0, (cudaStream_t)stream>>>((const uint32_t*)in, (uint32_t*)out, n);
  xp1::opcheck_k<1><<<blocks, 256, 0, (cudaStream_t)stream>>>((const uint32_t*)in, (uint32_t*)out, n);
  xp1::opcheck_k<2><<<blocks, 256, 0, (cudaStream_t)stream>>>((const uint32_t*)in, (uint32_t*)out, n);
  xp1::opcheck_k<3><<<blocks, 256, 0, (cudaStream_t)stream>>>((const uint32_t*)in, (uint32_t*)out, n);
  return (int)cudaGetLastError();
}

}  // extern "C"
