"""Power cost of each wait style used in moe_fused (sm_120, direction only).

One CTA per SM; warp 0 lane 0 is the releaser (sleeps until a %globaltimer deadline, then releases); NWW waiter warps wait
with the style under test. Every launch waits T_MS; launches run back to back for >= SEC s per sample; 5 repeats per
mode, interleaved, with an idle window of the same length before every round. Reported: J above idle per second, W, the
marginal W over the 'none' mode (resident kernel, no waiters) per waiting warp, SM clock, temperature, cap flags.

modes (waiters):
  none      no waiter warps (only the releaser): resident-kernel floor
  barsync   bar.sync (hardware CTA barrier; the releaser joins after the deadline)
  trywait   mbarrier.try_wait.parity loop, no suspend hint (= moe_fused mbar_wait / wgs_wait), ALL lanes
  trywait_h mbarrier.try_wait.parity with suspendTimeHint 0x989680 (CUTLASS ClusterBarrier style), all lanes
  trywait_ns try_wait + __nanosleep exponential backoff 8..100 ns (the b_work prototype), all lanes
  testwait  mbarrier.test_wait.parity hot loop (non-blocking), all lanes
  acq_hot   lane 0 ld.acquire.gpu poll of a global flag, no sleep; lanes 1..31 at __syncwarp
  acq_ns32  same + __nanosleep(32) (= moe_fused WGS xready / doneAs / finisher polls)
  acq_ns64  same + __nanosleep(64) (= skinny doneA polls, grid barrier)
  smem_hot  lane 0 volatile smem flag poll, no sleep
  sleep1us  lane 0 __nanosleep(1000) loop on a smem flag
  fma       every lane runs a dependent FMA chain until the deadline (busy reference)
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("CUDA_HOME", "/tmp/okc_cuda_slot")
os.environ["PATH"] = "/tmp/okc_cuda_slot/bin:" + os.environ.get("PATH", "")
os.environ.setdefault("MAX_JOBS", "1")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/okc_b_energy_ext")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a" if os.environ.get("WB_ARCH") == "90a" else "12.0")
import nvml_energy as NV  # noqa: E402
import torch  # noqa: E402
from torch.utils.cpp_extension import load_inline  # noqa: E402

MODES = ["none", "barsync", "trywait", "trywait_h", "trywait_ns", "testwait", "acq_hot", "acq_ns32", "acq_ns64",
         "smem_hot", "sleep1us", "fma"]
CUDA = r'''
#include <cuda_runtime.h>
#include <stdint.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int ldacq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p)); return v; }
template <int MODE>
__global__ void __launch_bounds__(1024, 1) waitk(unsigned long long T, int nww, int* gflag, int gen, float* sink) {
  __shared__ __align__(8) uint64_t bar;
  __shared__ volatile int sflag;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(su32(&bar)));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    sflag = 0;
  }
  __syncthreads();
  const unsigned long long t0 = gt();
  if (warp == 0) {  // releaser
    if (lane == 0) {
      while (gt() - t0 < T) __nanosleep(1000);
      if (MODE == 1 || MODE == 2 || MODE == 3 || MODE == 4 || MODE == 5)
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(su32(&bar)) : "memory");
      if (MODE == 6 || MODE == 7 || MODE == 8) asm volatile("st.release.gpu.global.b32 [%0], %1;\n" ::"l"(gflag + blockIdx.x), "r"(gen) : "memory");
      if (MODE == 9 || MODE == 10) sflag = 1;
    }
    __syncwarp();
    if (MODE == 0) asm volatile("bar.sync 1, %0;\n" ::"r"((nww + 1) * 32) : "memory");
    return;
  }
  if (MODE == 0) {
    asm volatile("bar.sync 1, %0;\n" ::"r"((nww + 1) * 32) : "memory");
  } else if (MODE == 1) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n" ::"r"(su32(&bar)), "r"(0) : "memory");
  } else if (MODE == 2) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n @!p bra W_%=;\n}\n" ::"r"(su32(&bar)), "r"(0), "r"(0x989680) : "memory");
  } else if (MODE == 3) {
    uint32_t ok, ns = 8;
    while (true) {
      asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(su32(&bar)), "r"(0) : "memory");
      if (ok) break;
      __nanosleep(ns);
      ns = ns < 64 ? ns * 2 : 100;
    }
  } else if (MODE == 4) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n" ::"r"(su32(&bar)), "r"(0) : "memory");
  } else if (MODE == 5) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n" ::"r"(su32(&bar)), "r"(0) : "memory");
  } else if (MODE >= 6 && MODE <= 8) {
    if (lane == 0) {
      if (MODE == 6) { while (ldacq(gflag + blockIdx.x) != gen) {} }
      if (MODE == 7) { while (ldacq(gflag + blockIdx.x) != gen) __nanosleep(32); }
      if (MODE == 8) { while (ldacq(gflag + blockIdx.x) != gen) __nanosleep(64); }
    }
    __syncwarp();
  } else if (MODE == 9) {
    if (lane == 0) { while (sflag == 0) {} }
    __syncwarp();
  } else if (MODE == 10) {
    if (lane == 0) { while (sflag == 0) __nanosleep(1000); }
    __syncwarp();
  } else if (MODE == 11) {
    float a = (float)tid * 1e-7f, b = 1.0001f, c = 1e-9f;
    while (gt() - t0 < T) {
#pragma unroll 64
      for (int i = 0; i < 1024; ++i) a = fmaf(a, b, c);
    }
    if (a == 12345.f) sink[tid] = a;
  }
}
void run(int mode, int64_t T_ns, int64_t nww, torch::Tensor gflag, int64_t gen, torch::Tensor sink, int64_t grid) {
  dim3 g(grid), b(32 * (mode == 99 ? 1 : (int)nww + 1));
  auto s = at::cuda::getCurrentCUDAStream();
  unsigned long long T = (unsigned long long)T_ns;
  int* f = gflag.data_ptr<int>();
  float* sk = sink.data_ptr<float>();
  switch (mode) {
    case 0: waitk<0><<<g, b, 0, s>>>(T, nww, f, gen, sk); break;
    case 1: waitk<1><<<g, b, 0, s>>>(T, nww, f, gen, sk); break;
    case 2: waitk<2><<<g, b, 0, s>>>(T, nww, f, gen, sk); break;
    case 3: waitk<3><<<g, b, 0, s>>>(T, nww, f, gen, sk); break;
    case 4: waitk<4><<<g, b, 0, s>>>(T, nww, f, gen, sk); break;
    case 6: waitk<6><<<g, b, 0, s>>>(T, nww, f, gen, sk); break;
    case 7: waitk<7><<<g, b, 0, s>>>(T, nww, f, gen, sk); break;
    case 8: waitk<8><<<g, b, 0, s>>>(T, nww, f, gen, sk); break;
    case 9: waitk<9><<<g, b, 0, s>>>(T, nww, f, gen, sk); break;
    case 10: waitk<10><<<g, b, 0, s>>>(T, nww, f, gen, sk); break;
    case 11: waitk<11><<<g, b, 0, s>>>(T, nww, f, gen, sk); break;
    case 99: waitk<1><<<g, b, 0, s>>>(T, 0, f, gen, sk); break;   // 'none': releaser only (block = 1 warp)
  }
}
'''
CPP = "void run(int64_t mode, int64_t T_ns, int64_t nww, torch::Tensor gflag, int64_t gen, torch::Tensor sink, int64_t grid);"
MODE_ID = {"none": 99, "barsync": 0, "trywait": 1, "trywait_h": 2, "trywait_ns": 3, "testwait": 4, "acq_hot": 6,
           "acq_ns32": 7, "acq_ns64": 8, "smem_hot": 9, "sleep1us": 10, "fma": 11}


def build():
    src = CUDA.replace("void run(int mode,", "#include <ATen/cuda/CUDAContext.h>\n#include <torch/extension.h>\nvoid run(int64_t mode,")
    arch = os.environ.get("WB_ARCH", "120")  # the local runs used 120; the box arm sets WB_ARCH=90a
    return load_inline(name="b_waitbench_v1" + ("" if arch == "120" else f"_sm{arch}"), cpp_sources=CPP, cuda_sources=src,
                       functions=["run"], extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo"],
                       verbose=False)


def main():
    SEC = float(os.environ.get("WB_SEC", "10"))
    REP = int(os.environ.get("WB_REP", "5"))
    T_MS = float(os.environ.get("WB_TMS", "20"))
    NWW = int(os.environ.get("WB_NWW", "16"))
    modes = os.environ.get("WB_MODES", ",".join(MODES)).split(",")
    out = os.environ.get("WB_OUT", os.path.join(HERE, "waitbench_out.json"))
    m = build()
    dev = torch.device("cuda")
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    gflag = torch.zeros(G, dtype=torch.int32, device=dev)
    sink = torch.zeros(1024, dtype=torch.float32, device=dev)
    gen = [0]

    def launch(mode):
        gen[0] += 1
        m.run(MODE_ID[mode], int(T_MS * 1e6), NWW, gflag, gen[0], sink, G)

    for md in modes:  # warm every mode once (and check it terminates)
        launch(md)
        torch.cuda.synchronize()
    res = {"grid": G, "nww": NWW, "T_ms": T_MS, "sec": SEC, "rep": REP, "rows": []}
    with NV.Sampler(0.01) as S:
        for r in range(REP):
            # idle window first (same length), then each mode in rotated order
            torch.cuda.synchronize()
            ti0 = time.perf_counter()
            time.sleep(SEC)
            ti1 = time.perf_counter()
            res["rows"].append({"rep": r, "mode": "IDLE", "t0": ti0, "t1": ti1, "J": S.energy_between(ti0, ti1), **S.stats(ti0, ti1)})
            order = modes[r % len(modes):] + modes[:r % len(modes)]
            for md in order:
                n = max(1, int(round(SEC * 1000 / T_MS)))
                torch.cuda.synchronize()
                time.sleep(0.5)  # let the 100 ms counter settle between modes
                t0 = time.perf_counter()
                for _ in range(n):
                    launch(md)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                row = {"rep": r, "mode": md, "launches": n, "t0": t0, "t1": t1, "J": S.energy_between(t0, t1), **S.stats(t0, t1)}
                res["rows"].append(row)
                print(f"rep {r} {md:10s} {row['J'] / (t1 - t0):7.2f} W  sm {row.get('sm_MHz_med')}  T {row.get('temp_C_max')}  "
                      f"cap {row.get('swcap_frac', 0):.2f}  {t1 - t0:.2f}s", flush=True)
            json.dump(res, open(out, "w"), indent=1)
    # summary
    idle = [x["J"] / (x["t1"] - x["t0"]) for x in res["rows"] if x["mode"] == "IDLE"]
    idle_w = statistics.median(idle)
    summ = {}
    for md in modes:
        ws = [x["J"] / (x["t1"] - x["t0"]) for x in res["rows"] if x["mode"] == md]
        summ[md] = {"W_med": statistics.median(ws), "W_min": min(ws), "W_max": max(ws), "W_above_idle_med": statistics.median(ws) - idle_w,
                    "sm_MHz_med": statistics.median(x["sm_MHz_med"] for x in res["rows"] if x["mode"] == md),
                    "temp_C_max": max(x["temp_C_max"] for x in res["rows"] if x["mode"] == md),
                    "swcap_frac_max": max(x["swcap_frac"] for x in res["rows"] if x["mode"] == md)}
    base = summ.get("none", {}).get("W_med")
    for md in modes:
        if base is not None and md != "none":
            summ[md]["W_over_none"] = summ[md]["W_med"] - base
            summ[md]["mW_per_waiting_warp"] = 1000 * (summ[md]["W_med"] - base) / (G * NWW)
    res["idle_W_med"] = idle_w
    res["idle_W_all"] = idle
    res["summary"] = summ
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({"idle_W_med": idle_w, "idle_W_range": [min(idle), max(idle)], "summary": summ}, indent=1))


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
        print("WB_BUILT")
    else:
        main()
