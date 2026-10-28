// h200/spec/fence-stress/stress.cu
//
// ADVERSARIAL stress test for the WAR proxy-fence question:
//
//   consumer threads READ a shared-memory stage with generic loads (ld.shared / ldmatrix), then arrive on the
//   "empty" mbarrier; the producer spins on that mbarrier and immediately issues a TMA (cp.async.bulk
//   global->shared) that OVERWRITES the same stage.  Is fence.proxy.async needed between the reads and the arrive?
//
// Failure mode we hunt: a consumer's earlier read returns the NEW (TMA-written) data instead of the OLD data.
//
// How the test maximises the chance of seeing it (see README):
//   * the producer is already blocked on the empty barrier when the consumer arrives, and reacts with a
//     test_wait spin (lowest possible latency) -- the overwrite TMA is issued a few tens of cycles after the arrive;
//   * every consumer issues BATCH wide LDS.128 (or ldmatrix.x4) at addresses whose 32 lanes all map to the same
//     4 banks (lane stride 128 B), so one warp instruction is a 32-way conflict: BATCH instructions put up to
//     BATCH*32 bank wavefronts per warp in the LSU queue;
//   * the arrive is issued IMMEDIATELY after the last load, with the loaded registers still live and unconsumed
//     (they are compared only afterwards), so at the moment of the arrive the queue is still unresolved;
//   * every TMA refill writes a DISTINCT pattern (the iteration number, mixed into every 32-bit word), so a read
//     that returns refill data from any later iteration is detected, identified by its distance, and logged.
//
// Variants (compile-time):
//   FENCE   : 0 none | 1 fence.proxy.async.shared::cta (what we ship) | 2 read-only sync_restrict form (PTX 9.4;
//             nvcc >= 13.4 lowers it to nothing on sm_90a, nvcc 13.0 cannot assemble it -> NOP, see infra.md)
//   READER  : 0 volatile inline-asm ld.shared.v4.b32 | 1 ldmatrix.sync.aligned.m8n8.x4.shared.b16 | 2 plain C++
//             uint4 loads (what the real rings use: *reinterpret_cast<const uint4*>(...))
//   CLOBBER : 1 mbarrier.arrive asm with ::: "memory" | 0 without
//   NWG     : 1, 2, 4 consumer warpgroups (+1 producer warp)
//   BATCH   : loads per thread per iteration (queue depth)
//   CONF    : lane stride in bytes for the vector readers: 128 = 32-way conflict, 32 = 8-way, 16 = none
//   NS      : ring stages
//   PWAIT   : producer spin: 0 test_wait (fastest reaction) | 1 try_wait (what our rings use)
//   POSCTRL : 1 = DELIBERATELY WRONG order (arrive, then delay, then read): must produce mismatches, proving the
//             detector works and the patterns distinguish iterations. 0 = the real protocol.
//
// Layout per iteration (POSCTRL=0):
//     wait full[s] -> BATCH reads -> FENCE -> arrive empty[s] -> compare registers against pattern of iteration it
//
// Build:  nvcc -O3 -arch=sm_90a -o stress stress.cu
// Run:    ./stress --list
//         ./stress --json out.json [--target-ms 1200] [--reps 2] [--graph-reps 2] [--ctas 132] [--only IDX]   (ONE index)

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>

#define STAGE_BYTES 16384
#define NPAT 256              // distinct refill patterns cycling in the global source buffer (4 MiB, L2 resident)
#define REC_MAX 4096
#define GRID_MAX 1024
#define MAX_LDS_BATCH 16

#define CUDA_CHECK(expr)                                                                        \
  do {                                                                                          \
    cudaError_t _e = (expr);                                                                    \
    if (_e != cudaSuccess) {                                                                    \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__,                \
              cudaGetErrorString(_e));                                                          \
      exit(1);                                                                                  \
    }                                                                                           \
  } while (0)

// ---------------------------------------------------------------- patterns

__host__ __device__ __forceinline__ uint32_t pat_word(uint32_t off, uint32_t itc) {
  // off = byte offset inside the stage, itc = iteration code (0..NPAT-1)
  return (itc * 0x9E3779B1u) ^ ((off >> 2) * 0x85EBCA6Bu);
}

struct MisRec {
  uint32_t cta, tid, it, off, got, exp, dist;
};

struct Out {
  unsigned long long* n_new;    // per CTA: words that hold a *later* iteration's pattern (= TMA overwrite observed)
  unsigned long long* n_unk;    // per CTA: words that match no known pattern (torn write / harness bug)
  unsigned long long* n_stale;  // per CTA: words that hold an *earlier* iteration's pattern (ring protocol bug)
  unsigned long long* n_reads;  // per CTA: 32-bit words checked
  unsigned* nrec;
  MisRec* rec;
};

// ---------------------------------------------------------------- device helpers

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

template <int FENCE>
__device__ __forceinline__ void proxy_fence() {
  if constexpr (FENCE == 1) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  } else if constexpr (FENCE == 2) {
    // PTX 9.4 read-only WAR proxy fence. nvcc 13.4 lowers it to NOTHING on sm_90a (MEASURED, infra.md
    // "Fence lowering"); the judge toolchain (CUDA 13.0) cannot assemble it, so it becomes an empty asm there.
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
    asm volatile("fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;" ::: "memory");
#else
    asm volatile("" ::: "memory");
#endif
  } else if constexpr (FENCE == 5) {
    // MEMBAR without the proxy part: does waiting for the loads alone suffice? (informative)
    asm volatile("fence.acq_rel.cta;" ::: "memory");
  } else if constexpr (FENCE == 3) {
    // control: same code with ONE extra warp instruction (WARPSYNC) before the arrive
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
  } else {
    asm volatile("" ::: "memory");
  }
}

template <int CLOBBER>
__device__ __forceinline__ unsigned long long empty_arrive(uint32_t bar) {
  unsigned long long state;
  if constexpr (CLOBBER) {
    asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
  } else {
    asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];" : "=l"(state) : "r"(bar));
  }
  return state;
}

template <int PWAIT>
__device__ __forceinline__ void prod_wait(uint32_t bar, uint32_t parity) {
  if constexpr (PWAIT == 0) {
    // tight spin, lowest possible reaction latency (adversarial choice)
    asm volatile(
        "{ .reg .pred P; W%=: mbarrier.test_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W%=; }" ::"r"(bar),
        "r"(parity)
        : "memory");
  } else {
    // what our rings use
    asm volatile(
        "{ .reg .pred P; W%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W%=; }" ::"r"(bar),
        "r"(parity)
        : "memory");
  }
}

__device__ __forceinline__ void cons_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{ .reg .pred P; W%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W%=; }" ::"r"(bar),
      "r"(parity)
      : "memory");
}

// ldmatrix.x4 address for instruction k: lane 8t+r supplies the START OF ROW r of tile t (16-byte aligned).
// Rows are 128 B apart, tiles occupy 1024 B, instruction k starts at 4k rows so tile t is at (4k+t)*128.
template <int BATCH>
__device__ __forceinline__ uint32_t ldmatrix_addr(int k, int lane) {
  return (uint32_t)(4 * k + (lane >> 3) + (lane & 7)) * 128u;
}

// Byte offset inside the stage of the 32-bit word that load k, sub-word j of `lane` reads.
// Mirrors exactly what the address arithmetic in the kernel hands to the load: the rows below are the ones the
// hardware fills for each lane, so a correct load must return pat_word(off, iteration).
template <int READER, int CONF, int BATCH>
__device__ __forceinline__ uint32_t read_off(int k, int j, int lane, int warp) {
  if constexpr (READER == 1) {
    // ldmatrix.x4: lane l gives the start of row (l&7) of tile (l>>3); reg t of lane l holds the 32-bit word at
    // tile_base(k,t) + (l/4)*128 + (l%4)*4   (16 b16 elements per row, rows 128 B apart)
    const uint32_t tile_base = (uint32_t)(4 * k + j) * 128u;
    return tile_base + (uint32_t)(lane >> 2) * 128u + (uint32_t)(lane & 3) * 4u;
  } else {
    constexpr int SLOTS = 4096 / CONF;
    constexpr int STEP = SLOTS / 32;
    const uint32_t region = (uint32_t)(warp & 3) * 4096u;
    return region + (uint32_t)((lane + k * STEP) & (SLOTS - 1)) * (uint32_t)CONF + (uint32_t)j * 4u;
  }
}

// ---------------------------------------------------------------- the kernel

template <int NWG, int READER, int FENCE, int CLOBBER, int BATCH, int NS, int PWAIT, int POSCTRL, int CONF>
__global__ void __launch_bounds__(32 + NWG * 128, 1) stress_kernel(const uint8_t* __restrict__ gpat, Out o,
                                                                  int iters) {
  extern __shared__ __align__(1024) uint8_t smem[];  // NS * STAGE_BYTES
  __shared__ __align__(8) uint64_t bar_full[NS], bar_empty[NS];
  __shared__ unsigned long long sh_new, sh_unk, sh_stale;

  const int tid = threadIdx.x;
  const uint32_t bf0 = smem_u32(bar_full), be0 = smem_u32(bar_empty);

  if (tid == 0) {
    for (int i = 0; i < NS; ++i) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bf0 + 8u * i) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(be0 + 8u * i), "r"(NWG * 128) : "memory");
    }
    sh_new = sh_unk = sh_stale = 0ull;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (tid == 0) {
    // ---------------- producer: blocked on empty[s], refills the instant it flips ----------------
    for (int it = 0; it < iters; ++it) {
      const int s = it & (NS - 1);
      if (it >= NS) prod_wait<PWAIT>(be0 + 8u * s, (uint32_t)((it / NS) - 1) & 1u);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bf0 + 8u * s),
                   "r"(STAGE_BYTES)
                   : "memory");
      asm volatile(
          "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
              smem_u32(smem + (size_t)s * STAGE_BYTES)),
          "l"(gpat + (size_t)(it & (NPAT - 1)) * STAGE_BYTES), "r"(STAGE_BYTES), "r"(bf0 + 8u * s)
          : "memory");
    }
  } else if (tid >= 32) {
    // ---------------- consumers ----------------
    const int ctid = tid - 32;
    const int warp = ctid >> 5, lane = ctid & 31;
    uint32_t bad_new = 0, bad_unk = 0, bad_stale = 0, reads = 0;

    for (int it = 0; it < iters; ++it) {
      const int s = it & (NS - 1);
      const uint8_t* st = smem + (size_t)s * STAGE_BYTES;
      cons_wait(bf0 + 8u * s, (uint32_t)(it / NS) & 1u);

      uint32_t v[BATCH][4];

      if constexpr (POSCTRL) {
        // deliberately wrong: hand the stage back FIRST, give the producer time to overwrite it, then read.
        (void)empty_arrive<CLOBBER>(be0 + 8u * s);
        const long long t0 = clock64();
        while (clock64() - t0 < 20000) {
        }
      }

      // ---- the read batch: BATCH wide loads, all in flight, no consumer of the data yet ----
      if constexpr (READER == 0) {
#pragma unroll
        for (int k = 0; k < BATCH; ++k) {
          const uint32_t addr = smem_u32(st) + read_off<READER, CONF, BATCH>(k, 0, lane, warp);
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(v[k][0]), "=r"(v[k][1]), "=r"(v[k][2]), "=r"(v[k][3])
                       : "r"(addr));
        }
      } else if constexpr (READER == 2) {
        const uint8_t* gp = reinterpret_cast<const uint8_t*>(st);
#pragma unroll
        for (int k = 0; k < BATCH; ++k) {
          const uint4 t = *reinterpret_cast<const uint4*>(gp + read_off<READER, CONF, BATCH>(k, 0, lane, warp));
          v[k][0] = t.x;
          v[k][1] = t.y;
          v[k][2] = t.z;
          v[k][3] = t.w;
        }
      } else {
#pragma unroll
        for (int k = 0; k < BATCH; ++k) {
          const uint32_t addr = smem_u32(st) + ldmatrix_addr<BATCH>(k, lane);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(v[k][0]), "=r"(v[k][1]), "=r"(v[k][2]), "=r"(v[k][3])
                       : "r"(addr));
        }
      }

      unsigned long long astate = 0;
      if constexpr (!POSCTRL) {
        proxy_fence<FENCE>();                        // (a)/(b): the thing under test
        uint32_t dep = 0;
        if constexpr (FENCE == 4) {
          // CONSUME (no fence): the arrive address depends on one destination register of EVERY load, through a
          // mask that is zero at run time but unknown to ptxas, so the arrive cannot issue before each load returned.
          const uint32_t zmask = (uint32_t)iters >> 31;
#pragma unroll
          for (int k = 0; k < BATCH; ++k) dep |= v[k][0] & zmask;
        }
        astate = empty_arrive<CLOBBER>(be0 + 8u * s + dep);  // hand the stage back IMMEDIATELY
      }

      // ---- only now consume the registers and check them against the OLD pattern ----
      // The compare sits in the arrive's control-dependence shadow (the gate is always true at run time, but ptxas
      // cannot know that).  Without it ptxas hoists the compare ALU in between the loads, the warp stalls on load 0
      // before issuing load 1, and only ~1 load is still in flight at the arrive instead of BATCH (MEASURED, SASS).
      const uint32_t itc = (uint32_t)it & (NPAT - 1);
      if (!POSCTRL && astate == 0xdeadbeefdeadbeefull) continue;  // never taken; opaque to the compiler
      uint32_t diff = 0;
#pragma unroll
      for (int k = 0; k < BATCH; ++k) {
#pragma unroll
        for (int j = 0; j < 4; ++j) diff |= v[k][j] ^ pat_word(read_off<READER, CONF, BATCH>(k, j, lane, warp), itc);
      }
      reads += BATCH * 4;
      if (diff) {
        // slow path: classify every mismatching word (cold).  k/j stay fully unrolled so the loaded values
        // remain SSA and ptxas does not spill the 32-word read batch to local memory in the hot path.
#pragma unroll
        for (int k = 0; k < BATCH; ++k) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t off = read_off<READER, CONF, BATCH>(k, j, lane, warp);
            const uint32_t exp = pat_word(off, itc);
            if (v[k][j] == exp) continue;
            uint32_t dist = 0xFFFFFFFFu, stale = 0;
#pragma unroll 1
            for (uint32_t d = 1; d < (uint32_t)NPAT; ++d) {
              if (pat_word(off, (itc + d) & (NPAT - 1)) == v[k][j]) {
                dist = d;
                break;
              }
            }
            if (dist == 0xFFFFFFFFu) {
#pragma unroll 1
              for (uint32_t d = 1; d < (uint32_t)NPAT; ++d) {
                if (pat_word(off, (itc + NPAT - d) & (NPAT - 1)) == v[k][j]) {
                  dist = d;
                  stale = 1;
                  break;
                }
              }
            }
            if (stale)
              ++bad_stale;
            else if (dist != 0xFFFFFFFFu)
              ++bad_new;
            else
              ++bad_unk;
            unsigned slot = 0xFFFFFFFFu;
            if (*o.nrec < REC_MAX) {  // racy read on purpose: after REC_MAX we only count
              slot = atomicAdd(o.nrec, 1u);
            }
            if (slot < REC_MAX) {
              MisRec r;
              r.cta = blockIdx.x;
              r.tid = (uint32_t)ctid;
              r.it = (uint32_t)it;
              r.off = off;
              r.got = v[k][j];
              r.exp = exp;
              r.dist = stale ? (0x80000000u | dist) : dist;
              o.rec[slot] = r;
            }
          }
        }
      }
    }
    if (bad_new) atomicAdd(&sh_new, (unsigned long long)bad_new);
    if (bad_unk) atomicAdd(&sh_unk, (unsigned long long)bad_unk);
    if (bad_stale) atomicAdd(&sh_stale, (unsigned long long)bad_stale);
    if (ctid == 0) o.n_reads[blockIdx.x] = reads;
  }

  __syncthreads();
  if (tid == 0) {
    o.n_new[blockIdx.x] = sh_new;
    o.n_unk[blockIdx.x] = sh_unk;
    o.n_stale[blockIdx.x] = sh_stale;
  }
}

// ---------------------------------------------------------------- host variant table

struct VarCfg {
  int nwg, reader, fence, clobber, batch, ns, pwait, posctrl, conf;
  const char* name;
};

static const char* kReaderName[] = {"lds.asm", "ldmatrix", "lds.cpp"};
static const char* kFenceName[] = {"nofence", "fence.full", "fence.readonly", "fence.nop", "consume", "fence.cta"};

static std::vector<VarCfg> build_variants() {
  std::vector<VarCfg> v;
  static char names[256][96];
  int n = 0;
  auto add = [&](int nwg, int reader, int fence, int clob, int batch, int ns, int pwait, int pos, int conf) {
    VarCfg c{nwg, reader, fence, clob, batch, ns, pwait, pos, conf, names[n]};
    snprintf(names[n], 96, "nwg%d_%s_%s_clob%d_b%d_c%d_ns%d_pw%d%s", nwg, kReaderName[reader], kFenceName[fence], clob,
             batch, conf, ns, pwait, pos ? "_POSCTRL" : "");
    ++n;
    return c;
  };
  // main matrix: fence x reader x warpgroups (clobber=1: the shipped form, 32-way conflicts)
  for (int f = 0; f <= 1; ++f)
    for (int r = 0; r <= 2; ++r)
      for (int w : {1, 2, 4}) v.push_back(add(w, r, f, 1, 8, 8, 0, 0, 128));
  // (c) the arrive without a "memory" clobber, where it can actually matter (plain C++ loads)
  for (int f = 0; f <= 1; ++f)
    for (int w : {1, 2, 4}) v.push_back(add(w, 2, f, 0, 8, 8, 0, 0, 128));
  // (c') the same on the asm read path (expected: no change, volatile asm order is fixed)
  for (int f = 0; f <= 1; ++f) v.push_back(add(4, 0, f, 0, 8, 8, 0, 0, 128));
  // extras
  v.push_back(add(4, 0, 2, 1, 8, 8, 0, 0, 128));   // read-only PTX 9.4 fence (NOP on nvcc 13.4 / judge 13.0)
  v.push_back(add(4, 0, 0, 1, 2, 8, 0, 0, 128));   // shallow queue, max iteration (release) rate
  v.push_back(add(4, 0, 0, 1, 16, 8, 0, 0, 128));  // deepest queue
  v.push_back(add(4, 0, 0, 1, 8, 8, 0, 0, 32));    // 8-way conflicts
  v.push_back(add(4, 0, 0, 1, 8, 8, 0, 0, 16));    // conflict-free, like real code
  v.push_back(add(4, 0, 0, 1, 8, 4, 0, 0, 128));   // shallow ring
  v.push_back(add(4, 0, 0, 1, 8, 8, 1, 0, 128));   // producer uses try_wait like our rings
  // fence controls at the same ring depth as the ns4 no-fence hit (dev-GPU-sized and H200-sized)
  v.push_back(add(4, 0, 3, 1, 8, 4, 0, 0, 128));  // NOP instead of the fence (cycle-sensitivity control)
  v.push_back(add(4, 0, 0, 1, 8, 2, 0, 0, 128));  // 2-stage ring: a race must show up at distance 2
  v.push_back(add(4, 0, 1, 1, 8, 2, 0, 0, 128));  // ... and its fenced control
  v.push_back(add(4, 0, 1, 1, 8, 4, 0, 0, 128));  // full fence
  v.push_back(add(4, 0, 2, 1, 8, 4, 0, 0, 128));  // read-only fence: lowers to NOTHING on nvcc 13.4 / judge 13.0
  v.push_back(add(4, 2, 1, 1, 8, 4, 0, 0, 128));  // full fence, C++ loads
  // positive controls: deliberately wrong order -- must report new-data mismatches
  v.push_back(add(4, 0, 0, 1, 8, 4, 0, 1, 128));
  v.push_back(add(4, 1, 0, 1, 8, 4, 0, 1, 128));
  // 2026-10-28 round 2 (indices 41..): CONSUME-before-arrive (no fence) and fence.acq_rel.cta only
  for (int r = 0; r <= 2; ++r)
    for (int w : {1, 2, 4}) v.push_back(add(w, r, 4, 1, 8, 8, 0, 0, 128));
  v.push_back(add(4, 2, 4, 0, 8, 8, 0, 0, 128));   // consume, C++ loads, no clobber
  v.push_back(add(4, 0, 4, 1, 16, 8, 0, 0, 128));  // consume, deepest queue
  v.push_back(add(4, 0, 4, 1, 8, 2, 0, 0, 128));   // consume, 2-stage ring
  for (int r = 0; r <= 2; ++r) v.push_back(add(4, r, 5, 1, 8, 8, 0, 0, 128));
  // same-run controls: the dirtiest no-fence cell and its full-fence twin
  v.push_back(add(1, 1, 0, 1, 8, 8, 0, 0, 128));
  v.push_back(add(1, 1, 1, 1, 8, 8, 0, 0, 128));
  return v;
}

static const std::vector<VarCfg>& variants() {
  static std::vector<VarCfg> v = build_variants();
  return v;
}

// ---------------------------------------------------------------- launcher

static int g_grid = 132;
typedef void (*LaunchFn)(const uint8_t*, Out, int);

template <int NWG, int READER, int FENCE, int CLOBBER, int BATCH, int NS, int PWAIT, int POSCTRL, int CONF>
static void launch_one(const uint8_t* g, Out o, int iters) {
  const size_t smem = (size_t)NS * STAGE_BYTES;
  // the attribute has to go on the KERNEL symbol, not on this host wrapper
  static bool once = [] {
    cudaFuncSetAttribute((const void*)&stress_kernel<NWG, READER, FENCE, CLOBBER, BATCH, NS, PWAIT, POSCTRL, CONF>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)((size_t)NS * STAGE_BYTES));
    return true;
  }();
  (void)once;
  stress_kernel<NWG, READER, FENCE, CLOBBER, BATCH, NS, PWAIT, POSCTRL, CONF>
      <<<g_grid, 32 + NWG * 128, smem>>>(g, o, iters);
}

static LaunchFn pick(const VarCfg& c, size_t& smem) {
  smem = (size_t)c.ns * STAGE_BYTES;
#define CASE(a_nwg, a_reader, a_fence, a_clob, a_batch, a_ns, a_pwait, a_pos, a_conf)              \
  if (c.nwg == a_nwg && c.reader == a_reader && c.fence == a_fence && c.clobber == a_clob &&        \
      c.batch == a_batch && c.ns == a_ns && c.pwait == a_pwait && c.posctrl == a_pos &&            \
      c.conf == a_conf)                                                                            \
    return &launch_one<a_nwg, a_reader, a_fence, a_clob, a_batch, a_ns, a_pwait, a_pos, a_conf>;
  // main matrix
  CASE(1, 0, 0, 1, 8, 8, 0, 0, 128) CASE(1, 0, 1, 1, 8, 8, 0, 0, 128) CASE(1, 1, 0, 1, 8, 8, 0, 0, 128)
  CASE(1, 1, 1, 1, 8, 8, 0, 0, 128) CASE(1, 2, 0, 1, 8, 8, 0, 0, 128) CASE(1, 2, 1, 1, 8, 8, 0, 0, 128)
  CASE(2, 0, 0, 1, 8, 8, 0, 0, 128) CASE(2, 0, 1, 1, 8, 8, 0, 0, 128) CASE(2, 1, 0, 1, 8, 8, 0, 0, 128)
  CASE(2, 1, 1, 1, 8, 8, 0, 0, 128) CASE(2, 2, 0, 1, 8, 8, 0, 0, 128) CASE(2, 2, 1, 1, 8, 8, 0, 0, 128)
  CASE(4, 0, 0, 1, 8, 8, 0, 0, 128) CASE(4, 0, 1, 1, 8, 8, 0, 0, 128) CASE(4, 1, 0, 1, 8, 8, 0, 0, 128)
  CASE(4, 1, 1, 1, 8, 8, 0, 0, 128) CASE(4, 2, 0, 1, 8, 8, 0, 0, 128) CASE(4, 2, 1, 1, 8, 8, 0, 0, 128)
  // no memory clobber, C++ loads
  CASE(1, 2, 0, 0, 8, 8, 0, 0, 128) CASE(1, 2, 1, 0, 8, 8, 0, 0, 128) CASE(2, 2, 0, 0, 8, 8, 0, 0, 128)
  CASE(2, 2, 1, 0, 8, 8, 0, 0, 128) CASE(4, 2, 0, 0, 8, 8, 0, 0, 128) CASE(4, 2, 1, 0, 8, 8, 0, 0, 128)
  // no memory clobber, asm loads
  CASE(4, 0, 0, 0, 8, 8, 0, 0, 128) CASE(4, 0, 1, 0, 8, 8, 0, 0, 128)
  // extras
  CASE(4, 0, 2, 1, 8, 8, 0, 0, 128) CASE(4, 0, 0, 1, 2, 8, 0, 0, 128) CASE(4, 0, 0, 1, 16, 8, 0, 0, 128)
  CASE(4, 0, 0, 1, 8, 8, 0, 0, 32) CASE(4, 0, 0, 1, 8, 8, 0, 0, 16) CASE(4, 0, 0, 1, 8, 4, 0, 0, 128)
  CASE(4, 0, 0, 1, 8, 8, 1, 0, 128)
  // positive controls
  CASE(4, 0, 3, 1, 8, 4, 0, 0, 128) CASE(4, 0, 0, 1, 8, 2, 0, 0, 128) CASE(4, 0, 1, 1, 8, 2, 0, 0, 128)
  CASE(4, 0, 1, 1, 8, 4, 0, 0, 128) CASE(4, 0, 2, 1, 8, 4, 0, 0, 128) CASE(4, 2, 1, 1, 8, 4, 0, 0, 128)
  CASE(4, 0, 0, 1, 8, 4, 0, 1, 128) CASE(4, 1, 0, 1, 8, 4, 0, 1, 128)
  // round 2: consume / fence.cta
  CASE(1, 0, 4, 1, 8, 8, 0, 0, 128) CASE(2, 0, 4, 1, 8, 8, 0, 0, 128) CASE(4, 0, 4, 1, 8, 8, 0, 0, 128)
  CASE(1, 1, 4, 1, 8, 8, 0, 0, 128) CASE(2, 1, 4, 1, 8, 8, 0, 0, 128) CASE(4, 1, 4, 1, 8, 8, 0, 0, 128)
  CASE(1, 2, 4, 1, 8, 8, 0, 0, 128) CASE(2, 2, 4, 1, 8, 8, 0, 0, 128) CASE(4, 2, 4, 1, 8, 8, 0, 0, 128)
  CASE(4, 2, 4, 0, 8, 8, 0, 0, 128) CASE(4, 0, 4, 1, 16, 8, 0, 0, 128) CASE(4, 0, 4, 1, 8, 2, 0, 0, 128)
  CASE(4, 0, 5, 1, 8, 8, 0, 0, 128) CASE(4, 1, 5, 1, 8, 8, 0, 0, 128) CASE(4, 2, 5, 1, 8, 8, 0, 0, 128)
#undef CASE
  fprintf(stderr, "internal: no instantiation for variant %s\n", c.name);
  exit(2);
}

// ---------------------------------------------------------------- run one variant, one launch mode

struct LaunchStats {
  double ms = 0;
  int iters = 0;
  unsigned long long words = 0, n_new = 0, n_unk = 0, n_stale = 0;
  unsigned nrec = 0;
};

static LaunchStats run_mode(const VarCfg& c, const uint8_t* gpat, Out o, int iters, int grid, bool graph, int reps) {
  size_t smem;
  g_grid = grid;
  LaunchFn fn = pick(c, smem);
  LaunchStats st;
  st.iters = iters;

  auto wall = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  double t0 = 0, t1 = 0;

  const size_t bytes = sizeof(unsigned long long) * GRID_MAX;
  if (!graph) {
    for (int r = 0; r < 2; ++r) {  // reset + warm
      CUDA_CHECK(cudaMemset(o.n_new, 0, bytes));
      CUDA_CHECK(cudaMemset(o.n_unk, 0, bytes));
      CUDA_CHECK(cudaMemset(o.n_stale, 0, bytes));
      CUDA_CHECK(cudaMemset(o.n_reads, 0, bytes));
      CUDA_CHECK(cudaMemset(o.nrec, 0, sizeof(unsigned)));
      fn<<<grid, 32 + c.nwg * 128, smem, 0>>>(gpat, o, iters);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemset(o.n_new, 0, bytes));
    CUDA_CHECK(cudaMemset(o.n_unk, 0, bytes));
    CUDA_CHECK(cudaMemset(o.n_stale, 0, bytes));
    CUDA_CHECK(cudaMemset(o.n_reads, 0, bytes));
    CUDA_CHECK(cudaMemset(o.nrec, 0, sizeof(unsigned)));
    CUDA_CHECK(cudaDeviceSynchronize());
    t0 = wall();
    for (int r = 0; r < reps; ++r) fn<<<grid, 32 + c.nwg * 128, smem, 0>>>(gpat, o, iters);
    CUDA_CHECK(cudaDeviceSynchronize());
    t1 = wall();
  } else {
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));  // a blocking stream may not capture here
    cudaGraph_t gr;
    cudaGraphExec_t ex;
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    CUDA_CHECK(cudaMemsetAsync(o.n_new, 0, bytes, s));
    CUDA_CHECK(cudaMemsetAsync(o.n_unk, 0, bytes, s));
    CUDA_CHECK(cudaMemsetAsync(o.n_stale, 0, bytes, s));
    CUDA_CHECK(cudaMemsetAsync(o.n_reads, 0, bytes, s));
    CUDA_CHECK(cudaMemsetAsync(o.nrec, 0, sizeof(unsigned), s));
    fn<<<grid, 32 + c.nwg * 128, smem, s>>>(gpat, o, iters);
    CUDA_CHECK(cudaStreamEndCapture(s, &gr));
    CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
    for (int r = 0; r < 2; ++r) {  // warm
      CUDA_CHECK(cudaGraphLaunch(ex, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      CUDA_CHECK(cudaMemsetAsync(o.n_new, 0, bytes, s));
      CUDA_CHECK(cudaMemsetAsync(o.n_unk, 0, bytes, s));
      CUDA_CHECK(cudaMemsetAsync(o.n_stale, 0, bytes, s));
      CUDA_CHECK(cudaMemsetAsync(o.n_reads, 0, bytes, s));
      CUDA_CHECK(cudaMemsetAsync(o.nrec, 0, sizeof(unsigned), s));
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    t0 = wall();
    for (int r = 0; r < reps; ++r) CUDA_CHECK(cudaGraphLaunch(ex, s));
    CUDA_CHECK(cudaDeviceSynchronize());  // cudaStreamSynchronize after a capture stream is unreliable here
    t1 = wall();
    CUDA_CHECK(cudaGraphExecDestroy(ex));
    CUDA_CHECK(cudaGraphDestroy(gr));
    CUDA_CHECK(cudaStreamDestroy(s));
  }
  st.ms = (t1 - t0) * 1000.0 / reps;

  std::vector<unsigned long long> h_new(GRID_MAX), h_unk(GRID_MAX), h_stale(GRID_MAX);
  CUDA_CHECK(cudaMemcpy(h_new.data(), o.n_new, bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_unk.data(), o.n_unk, bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_stale.data(), o.n_stale, bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&st.nrec, o.nrec, sizeof(unsigned), cudaMemcpyDeviceToHost));
  for (int i = 0; i < grid; ++i) {
    st.n_new += h_new[i];
    st.n_unk += h_unk[i];
    st.n_stale += h_stale[i];
  }
  st.words = (unsigned long long)iters * (unsigned long long)(c.nwg * 128) * c.batch * 4ull * (unsigned long long)grid;
  return st;
}

// ---------------------------------------------------------------- main

int main(int argc, char** argv) {
  const char* json_path = nullptr;
  double target_ms = 1200.0;
  int reps = 2, greps = 2, grid = 132;
  int only = -1;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--list")) {
      const auto& v = variants();
      for (size_t k = 0; k < v.size(); ++k) printf("%zu %s\n", k, v[k].name);
      return 0;
    } else if (!strcmp(argv[i], "--json") && i + 1 < argc) {
      json_path = argv[++i];
    } else if (!strcmp(argv[i], "--target-ms") && i + 1 < argc) {
      target_ms = atof(argv[++i]);
    } else if (!strcmp(argv[i], "--reps") && i + 1 < argc) {
      reps = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "--graph-reps") && i + 1 < argc) {
      greps = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "--ctas") && i + 1 < argc) {
      grid = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "--only") && i + 1 < argc) {
      only = atoi(argv[++i]);
    } else {
      fprintf(stderr,
              "usage: %s [--list] [--json F] [--target-ms MS] [--reps N] [--graph-reps N] [--ctas N] [--only IDX]\n",
              argv[0]);
      return 2;
    }
  }
  if (grid > GRID_MAX) grid = GRID_MAX;

  int dev = 0;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  int sms = prop.multiProcessorCount;
  if (grid > sms) grid = sms;
  fprintf(stderr, "device: %s sm_%d%d, %d SMs, grid=%d, smem/block max=%zu\n", prop.name, prop.major, prop.minor, sms,
          grid, (size_t)prop.sharedMemPerBlockOptin);

  // pattern source (all NPAT patterns, hot in L2)
  const size_t pat_bytes = (size_t)NPAT * STAGE_BYTES;
  std::vector<uint32_t> hp(pat_bytes / 4);
  for (int p = 0; p < NPAT; ++p)
    for (int i = 0; i < STAGE_BYTES / 4; ++i)
      hp[(size_t)p * (STAGE_BYTES / 4) + i] = pat_word((uint32_t)i * 4, (uint32_t)p);
  uint8_t* gpat = nullptr;
  CUDA_CHECK(cudaMalloc(&gpat, pat_bytes));
  CUDA_CHECK(cudaMemcpy(gpat, hp.data(), pat_bytes, cudaMemcpyHostToDevice));

  unsigned long long *n_new, *n_unk, *n_stale, *n_reads;
  unsigned* nrec;
  MisRec* rec;
  CUDA_CHECK(cudaMalloc(&n_new, sizeof(unsigned long long) * GRID_MAX));
  CUDA_CHECK(cudaMalloc(&n_unk, sizeof(unsigned long long) * GRID_MAX));
  CUDA_CHECK(cudaMalloc(&n_stale, sizeof(unsigned long long) * GRID_MAX));
  CUDA_CHECK(cudaMalloc(&n_reads, sizeof(unsigned long long) * GRID_MAX));
  CUDA_CHECK(cudaMalloc(&nrec, sizeof(unsigned)));
  CUDA_CHECK(cudaMalloc(&rec, sizeof(MisRec) * REC_MAX));
  Out o{n_new, n_unk, n_stale, n_reads, nrec, rec};

  const auto& vs = variants();
  FILE* fj = json_path ? fopen(json_path, "w") : nullptr;
  if (fj) {
    fprintf(fj, "{\"device\":\"%s\",\"cc\":\"%d.%d\",\"sms\":%d,\"grid\":%d,\"variants\":[\n", prop.name, prop.major,
            prop.minor, sms, grid);
  }

  bool first = true;
  for (size_t k = 0; k < vs.size(); ++k) {
    if (only >= 0 && (int)k != only) continue;
    const VarCfg& c = vs[k];
    if ((size_t)c.ns * STAGE_BYTES > (size_t)prop.sharedMemPerBlockOptin) {
      printf("%-52s SKIPPED: needs %zu B smem, device max %zu B\n", c.name, (size_t)c.ns * STAGE_BYTES,
             (size_t)prop.sharedMemPerBlockOptin);
      fflush(stdout);
      continue;
    }
    // calibrate: small run, then scale to target_ms
    LaunchStats cal = run_mode(c, gpat, o, 2000, grid, false, 1);
    int iters = 2000;
    if (cal.ms > 0) {
      double per = cal.ms / 2000.0;
      iters = (int)(target_ms / per);
      if (iters < 4000) iters = 4000;
      if (iters > 20000000) iters = 20000000;
    }
    LaunchStats eg = run_mode(c, gpat, o, iters, grid, false, reps);
    LaunchStats gr = run_mode(c, gpat, o, iters, grid, true, greps);

    printf("%-52s it=%-7d eager %7.1f ms %6.2f Gw/s new=%-6llu unk=%-4llu st=%-4llu | graph %7.1f ms new=%-6llu unk=%-4llu st=%-4llu (%.3f Gword)\n",
           c.name, iters, eg.ms, (double)eg.words / (eg.ms * 1e6), eg.n_new, eg.n_unk, eg.n_stale, gr.ms, gr.n_new,
           gr.n_unk, gr.n_stale, (double)(eg.words + gr.words) / 1e9);
    fflush(stdout);

    if (fj) {
      fprintf(fj,
              "%s{\"idx\":%zu,\"name\":\"%s\",\"nwg\":%d,\"reader\":\"%s\",\"fence\":\"%s\",\"clobber\":%d,"
              "\"batch\":%d,\"conf\":%d,\"ns\":%d,\"pwait\":%d,\"posctrl\":%d,\"iters\":%d,\"grid\":%d,"
              "\"eager\":{\"ms\":%.4f,\"words\":%llu,\"n_new\":%llu,\"n_unk\":%llu,\"n_stale\":%llu},"
              "\"graph\":{\"ms\":%.4f,\"words\":%llu,\"n_new\":%llu,\"n_unk\":%llu,\"n_stale\":%llu}}",
              first ? "" : ",\n", k, c.name, c.nwg, kReaderName[c.reader], kFenceName[c.fence], c.clobber, c.batch,
              c.conf, c.ns, c.pwait, c.posctrl, iters, grid, eg.ms, eg.words, eg.n_new, eg.n_unk, eg.n_stale, gr.ms,
              gr.words, gr.n_new, gr.n_unk, gr.n_stale);
      first = false;
      fflush(fj);
    }
    if (eg.n_new + eg.n_unk + eg.n_stale + gr.n_new + gr.n_unk + gr.n_stale) {
      unsigned nr = 0;
      CUDA_CHECK(cudaMemcpy(&nr, nrec, sizeof(unsigned), cudaMemcpyDeviceToHost));
      std::vector<MisRec> hr(nr < REC_MAX ? nr : REC_MAX);
      CUDA_CHECK(cudaMemcpy(hr.data(), rec, sizeof(MisRec) * hr.size(), cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < hr.size() && i < 5; ++i)
        printf("    rec: cta=%u tid=%u it=%u off=%u got=%08x exp=%08x dist=%d%s\n", hr[i].cta, hr[i].tid, hr[i].it,
               hr[i].off, hr[i].got, hr[i].exp, (int)(hr[i].dist & 0x7fffffffu),
               (hr[i].dist & 0x80000000u) ? " (stale)" : "");
    }
  }
  if (fj) {
    fprintf(fj, "\n]}\n");
    fclose(fj);
  }
  return 0;
}
