#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int kProducerCtAs = 96;
constexpr int kConsumerCtAs = 36;
constexpr int kThreads = 288;
constexpr int kSmemBytes = 214 * 1024;
constexpr int kFloat4PerCta = 18432;

struct ProbeParams {
  const uint4* weights;
  uint4* produced;
  uint64_t* consumed;
  uint64_t* ready;
  uint64_t* epochs;
  uint64_t* release_ns;
  uint64_t* acquire_ns;
};

__device__ __forceinline__ uint64_t globaltimer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ void release_one(uint64_t* p) {
  asm volatile("red.release.gpu.global.add.u64 [%0], %1;" ::"l"(p), "l"(1ull) : "memory");
}

__device__ __forceinline__ uint64_t acquire(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ void produce(const ProbeParams& p) {
  extern __shared__ __align__(1024) unsigned char arena[];
  const uint4* src = p.weights + blockIdx.x * kFloat4PerCta;
  uint4 acc = make_uint4(arena[0], 0, 0, 0);
  for (int i = threadIdx.x; i < kFloat4PerCta; i += kThreads) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(src + i));
    acc.x ^= v.x;
    acc.y ^= v.y;
    acc.z ^= v.z;
    acc.w ^= v.w;
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (threadIdx.x == 0) p.produced[blockIdx.x] = acc;
}

__global__ void __launch_bounds__(kThreads, 1) fused_probe(ProbeParams p) {
  __shared__ uint64_t epoch;
  if (threadIdx.x == 0) {
    epoch = p.epochs[blockIdx.x] + 1;
    p.epochs[blockIdx.x] = epoch;
  }
  __syncthreads();
  if (blockIdx.x < kProducerCtAs) {
    produce(p);
    __syncthreads();
    if (threadIdx.x == 0) {
      p.release_ns[blockIdx.x] = globaltimer_ns();
      release_one(p.ready);
    }
    return;
  }
  if (threadIdx.x == 0) {
    while (acquire(p.ready) < epoch * kProducerCtAs) {
    }
    p.acquire_ns[blockIdx.x] = globaltimer_ns();
  }
  __syncthreads();
  uint64_t acc = 0;
  for (int i = threadIdx.x; i < kProducerCtAs; i += kThreads) {
    const uint4 v = p.produced[i];
    acc += v.x ^ v.y ^ v.z ^ v.w;
  }
  if (threadIdx.x == 0) p.consumed[blockIdx.x] = acc;
}

__global__ void __launch_bounds__(kThreads, 1) pdl_producer(ProbeParams p) {
  produce(p);
  if (threadIdx.x == 0) p.release_ns[blockIdx.x] = globaltimer_ns();
}

__global__ void __launch_bounds__(kThreads, 1) pdl_consumer(ProbeParams p) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (threadIdx.x == 0) p.acquire_ns[blockIdx.x] = globaltimer_ns();
  __syncthreads();
  uint64_t acc = 0;
  for (int i = threadIdx.x; i < kProducerCtAs; i += kThreads) {
    const uint4 v = p.produced[i];
    acc += v.x ^ v.y ^ v.z ^ v.w;
  }
  if (threadIdx.x == 0) p.consumed[blockIdx.x] = acc;
}

void set_smem_limit(const void* kernel) {
  cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
}

}  // namespace

void launch_handoff_probes(const ProbeParams& p, cudaStream_t stream) {
  static bool initialized = false;
  if (!initialized) {
    set_smem_limit(reinterpret_cast<const void*>(fused_probe));
    set_smem_limit(reinterpret_cast<const void*>(pdl_producer));
    set_smem_limit(reinterpret_cast<const void*>(pdl_consumer));
    initialized = true;
  }

  cudaLaunchConfig_t fused_cfg = {};
  fused_cfg.gridDim = dim3(kProducerCtAs + kConsumerCtAs);
  fused_cfg.blockDim = dim3(kThreads);
  fused_cfg.dynamicSmemBytes = kSmemBytes;
  fused_cfg.stream = stream;
  cudaLaunchAttribute fused_attr;
  fused_attr.id = cudaLaunchAttributeCooperative;
  fused_attr.val.cooperative = 1;
  fused_cfg.attrs = &fused_attr;
  fused_cfg.numAttrs = 1;
  cudaLaunchKernelEx(&fused_cfg, fused_probe, p);

  pdl_producer<<<kProducerCtAs, kThreads, kSmemBytes, stream>>>(p);

  cudaLaunchConfig_t pdl_cfg = {};
  pdl_cfg.gridDim = dim3(kConsumerCtAs);
  pdl_cfg.blockDim = dim3(kThreads);
  pdl_cfg.dynamicSmemBytes = kSmemBytes;
  pdl_cfg.stream = stream;
  cudaLaunchAttribute pdl_attr;
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;
  pdl_cfg.attrs = &pdl_attr;
  pdl_cfg.numAttrs = 1;
  cudaLaunchKernelEx(&pdl_cfg, pdl_consumer, p);
}
