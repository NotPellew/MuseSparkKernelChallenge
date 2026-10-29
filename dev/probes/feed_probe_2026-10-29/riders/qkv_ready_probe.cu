// Rider R1 (Opus, megakernel tie-break §5.1): q/k/v readiness under a fixed DRAM budget. LAB ONLY, H200, standalone.
// Question: can design (a) (dev/research/megakernel/design_kimi.md §4) make the q/k/v rows of the decode qkv projection
// ready before the gate rows, by REPRIORITIZING the same 28.3 MB weight stream (OP3 0414: qkv sits at the single-kernel
// DRAM ceiling, so more CTAs alone do not help)?
// Proxy (not vjeux's sk2; same shape of work): the qkv weights as 96 row blocks x 12 units of 24 576 B (2304 rows x 12-bit
// x 8192 = 28.3 MB), stage-major in memory ([unit][row block]) as sk2 streams them; per CTA one producer lane issues
// cp.async.bulk into a 6-stage ring (sk2 qkv: 6 stages of ~26 KB), 4 consumer warps read every stage (16 B / thread /
// pass, XOR sink, like the feed probe's fp_stream), then hand the slot back after fence.proxy.async (WAR rule).
// Split-K fixups are modelled: a CTA that finishes part of a row block writes a 96 B partial (T=1: 24 rows x fp32) and
// does one atom.add.acq_rel on that row block's counter; the last arriver reads the partials (__ldcg) and stamps "ready".
// Arms (each its own CUDA graph, a 256 MB L2 READ before every replay, 20-replay interleaved rounds):
//   0 TODAY : 96 CTAs, CTA c streams row block c full-K (12 units); ready(c) = its end            -> calibration
//   A KIMI  : 90 CTAs stream-K over the 648 q/k/v units (row blocks 0..53) with fixups; 42 CTAs own the 42 gate row blocks
//   B STRICT: 132 CTAs stream-K over the q/k/v units first, then over the 504 gate units (fixups for both)
//   0n      : arm 0 compiled WITHOUT stamps (stamp / no-stamp A/A via CUDA events on the graph)
// Per replay (relative to the replay's earliest CTA start): END0 (arm 0: max end), QKV (max ready over row blocks 0..53),
// GATE (max ready over 54..95). Reported as medians; GO / NO-GO in the README use deltas vs END0 (the proxy is a pure
// stream, so its absolute times sit below sk2's 10.0 us; the deltas are what design (a) can move).
// usage: ./qkv_ready_probe [rounds=5]   (rounds x 20 replays per arm)
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA ERROR %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

namespace {
constexpr int RB = 96, UPB = 12, UNIT = 24576, NS = 6, QRB = 54;   // row blocks, units per block, unit bytes, ring, q/k/v blocks
constexpr int NTH = 160;                                            // warp 0 = producer, warps 1..4 = consumers
constexpr int QU = QRB * UPB, GU = (RB - QRB) * UPB;                // 648 q/k/v units, 504 gate units
constexpr int MAXR = 512;                                           // replays recorded per arm

struct Arg {
  const unsigned char* w;          // [UPB][RB][UNIT] stage-major
  float* part;                     // [RB][UPB piece slots][24] partials
  unsigned long long* cnt;         // [RB] monotonic per-row-block arrival counters (never reset)
  unsigned long long* need;        // [RB] arrivals per row block per launch (set by the host per arm)
  unsigned long long* epoch;       // [132] per-CTA launch counter (replay index = epoch - 1)
  unsigned long long* t_start;     // [MAXR][132]
  unsigned long long* t_ready;     // [MAXR][RB]
  unsigned* sink;
};

__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" :: "r"(b), "r"(par) : "memory");
}

// unit u of row block rb at its stage-major address
__device__ __forceinline__ const unsigned char* unit_ptr(const Arg& a, int rb, int u) { return a.w + ((size_t)u * RB + rb) * UNIT; }

// One CTA streams units [u0, u1) of the row blocks starting at rb0 (unit i -> row block rb0 + i / UPB, unit i % UPB)
// through the ring WITHOUT draining between row blocks. FIX = split-K: when the consumers finish the last unit of a row
// block inside [u0, u1), they (only they: named barrier 1 over the 128 consumer threads) write this piece's partial, one
// atom.add.acq_rel on the row block's counter, and the launch's last arriver reads the partials (__ldcg) and stamps
// ready; the producer keeps prefetching meanwhile. FIX = false: the CTA owns whole row blocks; ready = its last unit.
template <bool STAMP, bool FIX>
__device__ void stream_range(const Arg& a, int rb0, int u0, int u1, unsigned char* ring, uint64_t* full, uint64_t* empty,
                             int& slot_ctr, int rep, unsigned long long ep) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  __shared__ int last;
  unsigned acc = 0;
  int piece_start = u0;
  for (int i = u0; i < u1; ++i) {
    const int s = slot_ctr % NS;
    const uint32_t ph = (uint32_t)((slot_ctr / NS) & 1);
    const int rbl = i / UPB, rb = rb0 + rbl, u = i % UPB;
    if (warp == 0) {
      if (lane == 0) {
        if (slot_ctr >= NS) mb_wait(sa(&empty[s]), ph ^ 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(&full[s])), "r"(UNIT) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(sa(ring + (size_t)s * UNIT)), "l"(unit_ptr(a, rb, u)), "r"(UNIT), "r"(sa(&full[s])) : "memory");
      }
    } else {
      mb_wait(sa(&full[s]), ph);
      const uint4* src = reinterpret_cast<const uint4*>(ring + (size_t)s * UNIT);
      for (int k = threadIdx.x - 32; k < UNIT / 16; k += NTH - 32) { const uint4 v = src[k]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic reads of the slot before its async refill
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(&empty[s])) : "memory");
      const bool piece_end = (i + 1 == u1) || ((i + 1) % UPB == 0);
      if (piece_end) {
        if (FIX) {
          const int slot_p = piece_start % UPB;   // unique per piece of this row block (pieces start at distinct units)
          asm volatile("bar.sync 1, %0;" :: "n"(NTH - 32) : "memory");   // every consumer done with this piece
          if (warp == 1 && lane < 24) a.part[((size_t)rb * UPB + slot_p) * 24 + lane] = (float)(rb + slot_p + lane) + (float)(acc & 1);
          asm volatile("bar.sync 1, %0;" :: "n"(NTH - 32) : "memory");
          if (threadIdx.x == 32) {
            unsigned long long old;
            asm volatile("atom.add.acq_rel.gpu.global.u64 %0, [%1], 1;" : "=l"(old) : "l"(a.cnt + rb) : "memory");
            last = (old + 1) == ep * a.need[rb];   // launch ep owns arrivals ((ep-1) n, ep n]: monotonic, never reset
          }
          asm volatile("bar.sync 1, %0;" :: "n"(NTH - 32) : "memory");
          if (last && warp == 1) {
            float v = 0.f;
            if (lane < 24)
              for (int p = 0; p < UPB; ++p) v += __ldcg(a.part + ((size_t)rb * UPB + p) * 24 + lane);   // after the acquire
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
              if (STAMP) a.t_ready[(size_t)rep * RB + rb] = gt();
              if (v == -1.f) atomicAdd(a.sink, 1u);
            }
          }
        } else if (i + 1 == u1) {
          asm volatile("bar.sync 1, %0;" :: "n"(NTH - 32) : "memory");
          if (STAMP && threadIdx.x == 32) a.t_ready[(size_t)rep * RB + rb] = gt();
        }
        piece_start = i + 1;
      }
    }
    ++slot_ctr;
  }
  if (acc == 0x9e3779b9u) atomicAdd(a.sink, acc);   // keep the reads alive
}

template <int ARM, bool STAMP>
__global__ void __launch_bounds__(NTH, 1) probe(Arg a) {
  extern __shared__ __align__(1024) unsigned char smem[];
  __shared__ __align__(8) uint64_t full[NS], empty[NS];
  __shared__ unsigned long long ep_s;
  if (threadIdx.x == 0) {
    ep_s = a.epoch[blockIdx.x] + 1;
    a.epoch[blockIdx.x] = ep_s;
    for (int s = 0; s < NS; ++s) { mb_init(sa(&full[s]), 1); mb_init(sa(&empty[s]), NTH / 32 - 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const unsigned long long ep = ep_s;
  const int rep = (int)((ep - 1) % MAXR);
  if (STAMP && threadIdx.x == 0) a.t_start[(size_t)rep * 132 + blockIdx.x] = gt();
  int slot = 0;
  const int c = blockIdx.x;
  if (ARM == 0) {            // TODAY: CTA c owns row block c, full K
    stream_range<STAMP, false>(a, c, 0, UPB, smem, full, empty, slot, rep, ep);
  } else if (ARM == 1) {     // KIMI: 90 stream-K over q/k/v (fixups), 42 gate owners
    if (c < 90) {
      const int u0 = (int)((long long)QU * c / 90), u1 = (int)((long long)QU * (c + 1) / 90);
      stream_range<STAMP, true>(a, 0, u0, u1, smem, full, empty, slot, rep, ep);
    } else {
      stream_range<STAMP, false>(a, QRB + (c - 90), 0, UPB, smem, full, empty, slot, rep, ep);
    }
  } else {                   // STRICT: 132 stream-K over q/k/v first, then over gate (fixups for both, no ring drain)
    const int q0 = (int)((long long)QU * c / 132), q1 = (int)((long long)QU * (c + 1) / 132);
    stream_range<STAMP, true>(a, 0, q0, q1, smem, full, empty, slot, rep, ep);
    const int g0 = (int)((long long)GU * c / 132), g1 = (int)((long long)GU * (c + 1) / 132);
    stream_range<STAMP, true>(a, QRB, g0, g1, smem, full, empty, slot, rep, ep);
  }
}

__global__ void flush_read(const float4* b, size_t n, float* sink) {   // the judge's cold L2: READ a buffer > L2
  float s = 0.f;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const float4 v = __ldcg(b + i); s += v.x + v.y + v.z + v.w;
  }
  if (s == 1.2345f) *sink = s;
}

double med(std::vector<double> v) { if (v.empty()) return -1; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
}  // namespace

int main(int argc, char** argv) {
  const int rounds = argc > 1 ? atoi(argv[1]) : 5, per = 20;
  if (rounds * per + 8 > MAXR) { printf("too many replays\n"); return 1; }
  const size_t wbytes = (size_t)UPB * RB * UNIT;
  unsigned char* w; CK(cudaMalloc(&w, wbytes)); CK(cudaMemset(w, 3, wbytes));
  const size_t nf = (256ull << 20) / sizeof(float4);
  float4* fb; CK(cudaMalloc(&fb, nf * sizeof(float4))); CK(cudaMemset(fb, 0, nf * sizeof(float4)));
  float* fs; CK(cudaMalloc(&fs, 4));
  const int smem = NS * UNIT;   // 147 456 B ring
  // per-arm control blocks (never shared between arms)
  struct ArmCfg { const char* name; int grid; void (*k)(Arg); bool stamp; } cfg[4] = {
      {"TODAY", 96, probe<0, true>, true}, {"KIMI", 132, probe<1, true>, true},
      {"STRICT", 132, probe<2, true>, true}, {"TODAY_nostamp", 96, probe<0, false>, false}};
  Arg arg[4];
  std::vector<unsigned long long> need_h[4];
  for (int i = 0; i < 4; ++i) {
    CK(cudaFuncSetAttribute(cfg[i].k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    arg[i].w = w;
    CK(cudaMalloc(&arg[i].part, (size_t)RB * UPB * 24 * 4)); CK(cudaMemset(arg[i].part, 0, (size_t)RB * UPB * 24 * 4));
    CK(cudaMalloc(&arg[i].cnt, RB * 8)); CK(cudaMemset(arg[i].cnt, 0, RB * 8));
    CK(cudaMalloc(&arg[i].need, RB * 8));
    CK(cudaMalloc(&arg[i].epoch, 132 * 8)); CK(cudaMemset(arg[i].epoch, 0, 132 * 8));
    CK(cudaMalloc(&arg[i].t_start, (size_t)MAXR * 132 * 8)); CK(cudaMemset(arg[i].t_start, 0, (size_t)MAXR * 132 * 8));
    CK(cudaMalloc(&arg[i].t_ready, (size_t)MAXR * RB * 8)); CK(cudaMemset(arg[i].t_ready, 0, (size_t)MAXR * RB * 8));
    CK(cudaMalloc(&arg[i].sink, 4));
    // arrivals per row block per launch for this arm's fixups (host replica of the device partition)
    need_h[i].assign(RB, 0);
    auto add_streamk = [&](int rb0, int nunits, int ncta) {
      for (int c = 0; c < ncta; ++c) {
        int u0 = (int)((long long)nunits * c / ncta), u1 = (int)((long long)nunits * (c + 1) / ncta);
        for (int j = u0; j < u1;) { int rbl = j / UPB, e = std::min(u1, (rbl + 1) * UPB); need_h[i][rb0 + rbl]++; j = e; }
      }
    };
    if (i == 1) add_streamk(0, QU, 90);
    if (i == 2) { add_streamk(0, QU, 132); add_streamk(QRB, GU, 132); }
    for (int rb = 0; rb < RB; ++rb) if (need_h[i][rb] == 0) need_h[i][rb] = 1;
    CK(cudaMemcpy(arg[i].need, need_h[i].data(), RB * 8, cudaMemcpyHostToDevice));
  }
  cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cudaGraphExec_t g[4];
  for (int i = 0; i < 4; ++i) {
    cudaGraph_t gr;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    flush_read<<<264, 512, 0, s>>>(fb, nf, fs);
    cfg[i].k<<<cfg[i].grid, NTH, smem, s>>>(arg[i]);
    CK(cudaStreamEndCapture(s, &gr));
    CK(cudaGraphInstantiate(&g[i], gr, 0));
  }
  for (int i = 0; i < 4; ++i) for (int r = 0; r < 8; ++r) CK(cudaGraphLaunch(g[i], s));   // warm-up replays (indices 0..7)
  CK(cudaStreamSynchronize(s));
  // interleaved rounds: per round, 20 replays of each arm; the no-stamp A/A arm timed with events per round
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  std::vector<double> ev[2];   // [0] TODAY with stamps, [1] without (graph incl. the flush; same flush in both)
  for (int r = 0; r < rounds; ++r)
    for (int i = 0; i < 4; ++i) {
      CK(cudaEventRecord(e0, s));
      for (int k = 0; k < per; ++k) CK(cudaGraphLaunch(g[i], s));
      CK(cudaEventRecord(e1, s));
      CK(cudaEventSynchronize(e1));
      float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
      if (i == 0) ev[0].push_back(ms * 1e3 / per);
      if (i == 3) ev[1].push_back(ms * 1e3 / per);
    }
  CK(cudaStreamSynchronize(s));
  // read stamps
  double res[3][3];   // [arm][END/QKV/GATE]
  for (int i = 0; i < 3; ++i) {
    std::vector<unsigned long long> ts((size_t)MAXR * 132), tr((size_t)MAXR * RB);
    CK(cudaMemcpy(ts.data(), arg[i].t_start, ts.size() * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(tr.data(), arg[i].t_ready, tr.size() * 8, cudaMemcpyDeviceToHost));
    std::vector<double> e_end, e_q, e_g;
    for (int rep = 8; rep < 8 + rounds * per; ++rep) {
      unsigned long long t0 = ~0ull, qm = 0, gm = 0;
      bool ok = true;
      for (int c = 0; c < cfg[i].grid; ++c) { auto v = ts[(size_t)rep * 132 + c]; if (!v) ok = false; t0 = std::min(t0, v); }
      for (int rb = 0; rb < RB; ++rb) {
        auto v = tr[(size_t)rep * RB + rb];
        if (!v) { ok = false; continue; }
        if (rb < QRB) qm = std::max(qm, v); else gm = std::max(gm, v);
      }
      if (!ok) continue;
      e_q.push_back((qm - t0) / 1e3); e_g.push_back((gm - t0) / 1e3); e_end.push_back((std::max(qm, gm) - t0) / 1e3);
    }
    res[i][0] = med(e_end); res[i][1] = med(e_q); res[i][2] = med(e_g);
    printf("ARM %-7s n=%zu  END %.3f us  QKV_READY %.3f us  GATE_DONE %.3f us\n", cfg[i].name, e_end.size(), res[i][0], res[i][1], res[i][2]);
    if (e_end.size() < (size_t)(rounds * per) * 9 / 10) { printf("FAIL: too few complete stamp sets for %s\n", cfg[i].name); return 2; }
  }
  const double aa = med(ev[0]) - med(ev[1]);
  printf("STAMP_AA graph us/replay: stamps %.3f  no-stamps %.3f  delta %.3f\n", med(ev[0]), med(ev[1]), aa);
  const double end0 = res[0][0];
  for (int i = 1; i < 3; ++i)
    printf("DELTA %-6s QKV_READY - END0 %+.3f us  GATE_DONE - END0 %+.3f us\n", cfg[i].name, res[i][1] - end0, res[i][2] - end0);
  // pre-registered (README): GO if an arm has QKV_READY <= END0 - 2.0 us and GATE_DONE <= END0 + 0.3 us;
  // NO-GO if both arms have QKV_READY > END0 - 1.2 us or GATE_DONE > END0 + 0.5 us on the best-QKV arm
  bool go = false, nogo_q = true;
  int best = res[1][1] <= res[2][1] ? 1 : 2;
  for (int i = 1; i < 3; ++i) {
    if (res[i][1] <= end0 - 2.0 && res[i][2] <= end0 + 0.3) go = true;
    if (res[i][1] <= end0 - 1.2) nogo_q = false;
  }
  const bool nogo = nogo_q || res[best][2] > end0 + 0.5;
  printf("R1_DECISION %s (best arm %s)\n", go ? "GO" : (nogo ? "NO-GO" : "GRAY"), cfg[best].name);
  return 0;
}
