// mc_proto.cu (KernelLab zzg, 2026-10-29): functional prototype of lever (a), split-expert cluster-pair TMA multicast,
// on the WGS weight-stream geometry (16 stages of 36 KB per 256-row unit, 32 A units + 16 B units per expert, an
// NS-slot weight ring fed by one TMA producer warp, 16 consumer warps). No wgmma: the consumers checksum every stage
// they consume into out[pb][job][unit][stage] (plus an optional spin that stands in for the math), so a run proves
// (1) every (job, unit, stage) is consumed exactly once with the right bytes, (2) DRAM bytes (ncu), (3) the cross-CTA
// barrier protocol (no deadlock, no overwrite of a slot the partner still reads).
// MC=0: c1b's stream-K (cost-weighted contiguous stage ranges). MC=1: phase-A units of paired chunk jobs of one split
// expert (q0,q1), (q2,q3).. run as "pair units" on the two CTAs of a cluster in lockstep, each producer multicasting
// half of every stage (mask 0b11); singles get stream-K over the remaining per-CTA budget.
// build: nvcc -O3 -std=c++17 -arch=sm_120a (local, NS=2) | -arch=sm_90a -DNS=3 (H200 compile check)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
#include <cuda_runtime.h>
#ifndef NS
#define NS 2
#endif
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)
constexpr int UNIT_BYTES = 36864, NWARP = 16, NT = NWARP * 32, NTL = NT + 32;
constexpr int NE = 32, UA = 32, UB = 16, NST = 16, FT_T = 64;
__device__ constexpr int dCA[8] = {112, 135, 140, 158, 173, 185, 200, 207}, dCB[8] = {100, 104, 115, 123, 132, 144, 156, 174};
constexpr int CA[8] = {112, 135, 140, 158, 173, 185, 200, 207}, CB[8] = {100, 104, 115, 123, 132, 144, 156, 174};
struct Item { int pb, job, unit, s0, s1, pair; };  // stages [s0, s1) of (job, unit)
struct Job { int e, cnt; };

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(c)); }
__device__ __forceinline__ void mb_wait(uint64_t* b, uint32_t ph) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n" ::"r"(su32(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory"); }
__device__ __forceinline__ void mb_arrive_peer(uint64_t* b, uint32_t peer) {
  uint32_t ra;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(su32(b)), "r"(peer));
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(ra) : "memory");
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t cta_rank() { uint32_t r; asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }

__global__ void fill(uint32_t* w, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint32_t x = (uint32_t)i * 2654435761u ^ (uint32_t)(i >> 32) * 40503u; x ^= x >> 15; x *= 2246822519u; x ^= x >> 13;
    w[i] = x;
  }
}
// reference: per (pb, e, unit, stage) sum of the stage's words
__global__ void refsum(const uint32_t* wA, const uint32_t* wB, unsigned long long* rA, unsigned long long* rB) {
  const int pb = blockIdx.y, nunit = NE * (pb ? UB : UA) * NST;
  if ((int)blockIdx.x >= nunit) return;
  const uint32_t* src = (pb ? wB : wA) + (size_t)blockIdx.x * (UNIT_BYTES / 4);
  unsigned long long s = 0;
  for (int i = threadIdx.x; i < UNIT_BYTES / 4; i += blockDim.x) s += src[i];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) atomicAdd((pb ? rB : rA) + blockIdx.x, s);
}

struct P {
  const unsigned char *wA, *wB; const Item* items; const int* ibeg;  // items of CTA c: [ibeg[c], ibeg[c + 1])
  const Job* jobs; unsigned long long* out; int spin, mode;  // mode 1 multicast, 2 pair schedule + plain full copies (isolates multicast cost)
};
__global__ void __launch_bounds__(NTL, 1) stream(P p) {
  extern __shared__ __align__(128) unsigned char ring[];
  __shared__ __align__(8) uint64_t bars[3 * NS];  // full | empty (own consumers) | peer-empty (partner's consumers)
  uint64_t *bF = bars, *bE = bars + NS, *bP = bars + 2 * NS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t rank = cta_rank(), peer = rank ^ 1u;
  if (tid == 0) {
    for (int k = 0; k < NS; ++k) { mb_init(bF + k, 1); mb_init(bE + k, NWARP); mb_init(bP + k, NWARP); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_sync();  // the partner's barriers exist before any multicast / remote arrive
  const int i0 = p.ibeg[blockIdx.x], i1 = p.ibeg[blockIdx.x + 1];
  if (warp == NWARP) {  // producer warp
    if (lane == 0) {
      int n = 0;
      for (int it = i0; it < i1; ++it) {
        const Item I = p.items[it];
        const int ubl = I.pb ? UB : UA;
        const unsigned char* base = (I.pb ? p.wB : p.wA);
        for (int st = I.s0; st < I.s1; ++st, ++n) {
          const int ws = n % NS; const uint32_t ph = (uint32_t)(n / NS) & 1u;
          if (n >= NS) { mb_wait(bE + ws, ph ^ 1u); if (I.pair) mb_wait(bP + ws, ph ^ 1u); }
          const unsigned char* src = base + ((size_t)((p.jobs[I.job].e * ubl + I.unit) * NST + st)) * UNIT_BYTES;
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(bF + ws)), "r"(UNIT_BYTES) : "memory");
          if (I.pair && p.mode == 1) {  // my half to both CTAs (same smem offsets, each CTA's own full barrier)
            const uint32_t h = UNIT_BYTES / 2;
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                         ::"r"(su32(ring + ws * UNIT_BYTES + rank * h)), "l"(src + rank * h), "r"(h), "r"(su32(bF + ws)), "h"((uint16_t)3) : "memory");
          } else {
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         ::"r"(su32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(su32(bF + ws)) : "memory");
          }
        }
      }
    }
  } else {  // consumers
    int n = 0;
    for (int it = i0; it < i1; ++it) {
      const Item I = p.items[it];
      const int nunit = I.pb ? UB : UA, njob_base = I.pb ? 1 : 0;
      (void)njob_base;
      const int ntt = (p.jobs[I.job].cnt + 7) >> 3;
      for (int st = I.s0; st < I.s1; ++st, ++n) {
        const int ws = n % NS; const uint32_t ph = (uint32_t)(n / NS) & 1u;
        mb_wait(bF + ws, ph);
        const uint32_t* s = reinterpret_cast<const uint32_t*>(ring + ws * UNIT_BYTES) + warp * (UNIT_BYTES / 4 / NWARP);
        unsigned long long acc = 0;
        for (int i = lane; i < UNIT_BYTES / 4 / NWARP; i += 32) acc += s[i];
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // generic reads before the next TMA write
        for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(~0u, acc, o);
        __syncwarp();
        if (lane == 0) {
          mb_arrive(bE + ws);
          if (I.pair) mb_arrive_peer(bP + ws, peer);
          atomicAdd(p.out + ((size_t)(I.pb * 4096 + I.job) * nunit + I.unit) * NST + st, acc);
        }
        if (p.spin) { const long long t0 = clock64(); while (clock64() - t0 < (long long)p.spin * (I.pb ? dCB : dCA)[ntt - 1] / 100) {} }
      }
    }
  }
  cluster_sync();  // no CTA leaves while its partner may still arrive on its barriers
}

// ------------------------------------------------------------------------------------------------ host schedule
static int cost(int pb, int cnt) { return (pb ? CB : CA)[((cnt + 7) >> 3) - 1]; }
// stream-K over a list of (job, unit) with per-CTA cost budgets: contiguous stage ranges, cut anywhere
static void streamk(int pb, const std::vector<std::pair<int,int>>& units, const std::vector<Job>& jobs,
                    const std::vector<double>& budget, std::vector<std::vector<Item>>& out) {
  const int G = (int)budget.size();
  int c = 0; double used = 0;
  for (auto& u : units) {
    const int cs = cost(pb, jobs[u.first].cnt);
    int s = 0;
    while (s < NST) {
      while (c < G - 1 && used + cs * 0.5 > budget[c]) { ++c; used = 0; }
      // take stages while under budget (always >= 1)
      int s1 = s;
      while (s1 < NST && (c == G - 1 || used + cs * 0.5 <= budget[c])) { used += cs; ++s1; }
      if (s1 == s) { used += cs; ++s1; }
      out[c].push_back({pb, u.first, u.second, s, s1, 0});
      s = s1;
    }
  }
}
int main(int argc, char** argv) {
  // argv: counts_line_index mc mcmin spin reps
  const int line = argc > 1 ? atoi(argv[1]) : 0, MC = argc > 2 ? atoi(argv[2]) : 1, MCMIN = argc > 3 ? atoi(argv[3]) : 1;
  const int spin = argc > 4 ? atoi(argv[4]) : 0, reps = argc > 5 ? atoi(argv[5]) : 1, mode = getenv("MC_MODE") ? atoi(getenv("MC_MODE")) : 1;
  FILE* f = fopen(argc > 6 ? argv[6] : "counts.txt", "r");
  if (!f) { printf("no counts\n"); return 2; }
  int bs = 0, seed = 0, extra = 0, cnt[NE];
  for (int l = 0; l <= line; ++l) {
    if (fscanf(f, "%d %d %d", &bs, &seed, &extra) != 3) { printf("bad line\n"); return 2; }
    for (int e = 0; e < NE; ++e) if (fscanf(f, "%d", &cnt[e]) != 1) return 2;
  }
  fclose(f);
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  const int G = prop.multiProcessorCount & ~1, C = G / 2;
  // jobs as c1b's WGS routing: chunk jobs (cnt > SK_T: chunks of FT_T, expert order) first, then single jobs
  std::vector<Job> jobs; std::vector<std::pair<int,int>> pairs;  // pairs: (job a, job b) of one expert
  for (int e = 0; e < NE; ++e) if (cnt[e] > 8) {
    const int first = (int)jobs.size();
    for (int q = 0; q * FT_T < cnt[e]; ++q) jobs.push_back({e, std::min(FT_T, cnt[e] - q * FT_T)});
    for (int q = 0; q + 1 < (int)jobs.size() - first; q += 2)
      if (((jobs[first + q + 1].cnt + 7) >> 3) >= MCMIN) pairs.push_back({first + q, first + q + 1});
  }
  for (int e = 0; e < NE; ++e) if (cnt[e] > 0 && cnt[e] <= 8) jobs.push_back({e, cnt[e]});
  if (!MC) pairs.clear();
  std::vector<char> paired(jobs.size(), 0);
  for (auto& pr : pairs) paired[pr.first] = paired[pr.second] = 1;
  std::vector<std::vector<Item>> per(G);
  // phase A: pair units round-robin over clusters (whole units, lockstep), then singles stream-K on the remainder
  std::vector<double> load(G, 0.0);
  double totA = 0;
  for (size_t j = 0; j < jobs.size(); ++j) if (!paired[j]) totA += (double)UA * NST * cost(0, jobs[j].cnt);
  int pu = 0;
  for (auto& pr : pairs) for (int ub = 0; ub < UA; ++ub, ++pu) {
    const int k = pu % C;
    const double cs = (double)NST * std::max(cost(0, jobs[pr.first].cnt), cost(0, jobs[pr.second].cnt));
    per[2 * k].push_back({0, pr.first, ub, 0, NST, 1});
    per[2 * k + 1].push_back({0, pr.second, ub, 0, NST, 1});
    load[2 * k] += cs; load[2 * k + 1] += cs; totA += 2 * cs;
  }
  std::vector<double> bud(G);
  for (int c = 0; c < G; ++c) bud[c] = std::max(0.0, totA / G - load[c]);
  std::vector<std::pair<int,int>> su;
  for (size_t j = 0; j < jobs.size(); ++j) if (!paired[j]) for (int ub = 0; ub < UA; ++ub) su.push_back({(int)j, ub});
  { double sb = 0; for (double b : bud) sb += b; double need = 0; for (auto& u : su) need += NST * cost(0, jobs[u.first].cnt);
    for (double& b : bud) b *= sb > 0 ? need / sb : 1.0; }
  streamk(0, su, jobs, bud, per);
  // phase B: c1b stream-K, unchanged (v1 pairs phase A only)
  std::vector<std::pair<int,int>> sb;
  double totB = 0;
  for (size_t j = 0; j < jobs.size(); ++j) for (int ub = 0; ub < UB; ++ub) { sb.push_back({(int)j, ub}); totB += NST * cost(1, jobs[j].cnt); }
  std::vector<double> budB(G, totB / G);
  streamk(1, sb, jobs, budB, per);
  std::vector<Item> items; std::vector<int> ibeg(G + 1, 0);
  double maxload = 0;
  for (int c = 0; c < G; ++c) {
    ibeg[c] = (int)items.size();
    double l = 0; for (auto& I : per[c]) { items.push_back(I); l += (I.s1 - I.s0) * (double)cost(I.pb, jobs[I.job].cnt); }
    maxload = std::max(maxload, l);
  }
  ibeg[G] = (int)items.size();
  // device
  const size_t nA = (size_t)NE * UA * NST * UNIT_BYTES, nB = (size_t)NE * UB * NST * UNIT_BYTES;
  unsigned char *wA, *wB; CK(cudaMalloc(&wA, nA)); CK(cudaMalloc(&wB, nB));
  fill<<<1024, 256>>>((uint32_t*)wA, nA / 4); fill<<<1024, 256>>>((uint32_t*)(wB), nB / 4);
  unsigned long long *rA, *rB, *out;
  CK(cudaMalloc(&rA, (size_t)NE * UA * NST * 8)); CK(cudaMalloc(&rB, (size_t)NE * UB * NST * 8));
  CK(cudaMemset(rA, 0, (size_t)NE * UA * NST * 8)); CK(cudaMemset(rB, 0, (size_t)NE * UB * NST * 8));
  refsum<<<dim3(NE * UA * NST, 2), 256>>>((uint32_t*)wA, (uint32_t*)wB, rA, rB);
  const size_t outn = (size_t)2 * 4096 * UA * NST;
  CK(cudaMalloc(&out, outn * 8));
  Item* dI; int* dB; Job* dJ;
  CK(cudaMalloc(&dI, std::max<size_t>(1, items.size()) * sizeof(Item))); CK(cudaMalloc(&dB, (G + 1) * 4)); CK(cudaMalloc(&dJ, jobs.size() * sizeof(Job) + 8));
  CK(cudaMemcpy(dI, items.data(), items.size() * sizeof(Item), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB, ibeg.data(), (G + 1) * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dJ, jobs.data(), jobs.size() * sizeof(Job), cudaMemcpyHostToDevice));
  const int smem = NS * UNIT_BYTES;
  CK(cudaFuncSetAttribute(stream, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cudaLaunchConfig_t cfg = {}; cudaLaunchAttribute at[1];
  cfg.gridDim = dim3(G); cfg.blockDim = dim3(NTL); cfg.dynamicSmemBytes = smem;
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int ncl = 0; CK(cudaOccupancyMaxActiveClusters(&ncl, stream, &cfg));
  P prm{wA, wB, dI, dB, dJ, out, spin, mode};
  unsigned char* flush; CK(cudaMalloc(&flush, 256 << 20));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  std::vector<float> ts;
  bool ok = true; long bad = 0;
  for (int r = 0; r < reps; ++r) {
    CK(cudaMemset(out, 0, outn * 8));
    CK(cudaMemset(flush, r & 255, 256 << 20));
    CK(cudaEventRecord(e0));
    CK(cudaLaunchKernelEx(&cfg, stream, prm));
    CK(cudaEventRecord(e1));
    CK(cudaDeviceSynchronize());
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); ts.push_back(ms * 1000.f);
    // check: every (job, unit, stage) of both phases equals the expert's reference sum (exactly once)
    std::vector<unsigned long long> h(outn), hA((size_t)NE * UA * NST), hB((size_t)NE * UB * NST);
    CK(cudaMemcpy(h.data(), out, outn * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hA.data(), rA, hA.size() * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hB.data(), rB, hB.size() * 8, cudaMemcpyDeviceToHost));
    for (int pb = 0; pb < 2; ++pb) {
      const int nu = pb ? UB : UA;
      for (size_t j = 0; j < jobs.size(); ++j) for (int ub = 0; ub < nu; ++ub) for (int st = 0; st < NST; ++st) {
        const unsigned long long got = h[((size_t)(pb * 4096 + j) * nu + ub) * NST + st];
        const unsigned long long want = (pb ? hB : hA)[((size_t)jobs[j].e * nu + ub) * NST + st];
        if (got != want) { ok = false; ++bad; }
      }
    }
  }
  std::sort(ts.begin(), ts.end());
  long npu = (long)pairs.size() * UA;
  printf("bs=%d seed=%d extra=%d jobs=%zu pairs=%zu MC=%d MCMIN=%d G=%d clusters_fit=%d pair_units=%ld "
         "mode=%d expected_A_bytes_saved_MB=%.1f max_cta_cost=%.0f spin=%d time_med_us=%.1f check=%s bad=%ld\n",
         bs, seed, extra, jobs.size(), pairs.size(), MC, MCMIN, G, ncl, npu, mode, npu * NST * (double)UNIT_BYTES / 1e6, maxload,
         spin, ts[ts.size() / 2], ok ? "PASS" : "FAIL", bad);
  return ok ? 0 : 1;
}
