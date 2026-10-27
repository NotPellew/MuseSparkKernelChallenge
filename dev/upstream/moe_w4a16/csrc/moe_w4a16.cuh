// moe_w4a16.cuh - NVFP4 (W4A16) routed-experts kernels for Muse Spark, EP8 rank (32 local experts), Hopper (sm_90).
//
// Source of truth: problems/moe_w4a16/cand_r18_fb.py (the "board file", judge run 388ba81ab5f941aa, 1.912x over SGLang's Marlin
// MoE path). This header contains the device code of every configuration that file ships and nothing else: the lab variants
// (cp.async / TMA / producer-warp weight rings, interleaved layouts, single-kernel path, fused combine, L2-prefetch features,
// the old dequant) are gone. Compile-time-dead code was removed; live statements were not touched, so that the ptxas output of
// every kernel is the board build's (tools/ + evidence/ show the SASS comparison; README section 6).
//
// ------------------------------------------------------------------------------------------------------------------------
// WHAT THE THREE KERNELS DO (one MoE layer step; bs tokens, each routed to 8 of 256 experts, 32 experts local)
//
//   K1  gemm_kernel<GATED = true>   inter[p] = silu(gate) * up,  [gate | up] = x[token(p)] @ W13[e(p)]^T        (bf16 out)
//   K2  gemm_kernel<GATED = false>  y[p]     = inter[p] @ W2[e(p)]^T                                           (fp32 out)
//   K3  combine_kernel              out[t]   = sum_slots gate_weight * rmsnorm((1 + w) * y[p]),  bf16            (one CTA per token)
//
//   p = token * 8 + slot is a (token, expert) pair. Both GEMMs are grouped GEMMs over the experts that received tokens:
//   every CTA re-derives the same routing from `ids` (build_routing: per local expert the sorted list of its pairs, a prefix
//   sum, the task list), so no host sync, no routing kernel and no metadata buffer exist; the grid is a persistent grid-stride
//   loop over tasks. A task = (expert, tile of up to 8 * NT8 tokens, group of weight row blocks). The weights (NVFP4 codes +
//   E4M3 block scales, pre-ordered in fragment order by the host repack) are streamed from HBM once per task with plain
//   16-byte loads held in registers (DSS super-steps ahead), dequantised to BF16 in registers (dequant13) and multiplied on
//   the tensor cores with mma.sync.m16n8k16 (A = weights, B = the x tile from a small shared-memory ring), FP32 accumulation.
//   Decode is memory-bound: the aim is to keep HBM streaming; the tile width (NT8) trades re-dequantisation (once per tile)
//   against tail effects, KS splits K across warps (k-slices, reduced through shared memory).
//
//   Roles of the three kernels in the chain K1 -> K2 -> K3 (K2 and K3 are PDL-launched behind their predecessor, K1 is not; see below):
//     K1 is the only kernel that reads the activations x; K2 reads `inter` (K1's output) and W2; K3 reads y.
//
// ------------------------------------------------------------------------------------------------------------------------
// THE NIBBLE LAYOUT (POS13) AND dequant13
//
//   An NVFP4 code is 4 bits: sign s, exponent e1 e0, mantissa m (E2M1: value = (-1)^s * 2^(e-1) * (1 + m/2), e = 0: m/2). The MMA wants
//   BF16 A-fragment registers (two values each). Put the code's bits at BF16 bit 15 (s), 8 (e1), 7 (e0), 6 (m): the 16-bit pattern IS a
//   BF16 whose value is the E2M1 value times 2^-126 (the two exponent bits sit in the lowest bits of the exponent field; e = 0 becomes a
//   BF16 subnormal with the same ratio). So four registers of eight codes are made by one shift/rotate and one mask each, M = 0x81C081C0
//   selecting those four bits of both halves. The host repack (muse_moe/repack.py, POS13) stores the eight codes of a 32-bit word at the
//   bit positions dequant13 reads:
//       a0 = (q << 2) & M,  a1 = (q << 6) & M,  a2 = rotl(q, 12) & M,  a3 = (q & 0x81808180) | (rotl(q, 8) & 0x00400040)
//   i.e. 9 integer instructions for four registers (the layout of the previous round needed 11). The block scale enters as a BF16 pair
//   sf * 2^118 (scale2x; the fast path builds it from the E4M3 byte with PRMT + IMAD, the generic path from a LUT), so
//   code * scale = E2M1 * sf * 2^-8 after one HMUL2, and the epilogue multiplies by gs = tensor scale * 256 (a.gsc) in FP32: exact.
//   The repack is a LOSSLESS permutation of the 4-bit codes (the weights stay NVFP4: 4 bits per code, E4M3 block scales, FP32 tensor
//   scale; nothing is stored wider). Codes of a 16-element group whose scale byte is 0 are zeroed by the repack (value 0 either way).
//   The fast scale path needs every scale byte to be 0 or a positive normal E4M3 (checked by the repack, repack.scales_are_fast);
//   otherwise the *_genscale kernels (SFGEN) run.
//
// ------------------------------------------------------------------------------------------------------------------------
// THE DFL DATAFLOW (PDL chain with per-expert release counters; "lazy flush")
//
//   Plain PDL would make K2 wait (griddepcontrol.wait) for ALL of K1. DFL lets a K2 CTA start working on an expert as soon
//   as K1 has finished THAT expert, through a counter per local expert (rdy[32], zero between calls):
//
//   RELEASE (K1, in phase_loop): a CTA counts, in shared memory, how many of its tasks belong to each expert. In its last FL
//     tasks (FL = a.dfl, 2 or 3, "lazy flush window") it flushes the counts of the tasks done so far:
//         __syncthreads();                       // every warp's inter stores of the CTA's tasks happen-before warp 0's fence
//         warp 0: fence.acq_rel.gpu;             // cumulative release (the pattern grid.sync uses)
//                 red.relaxed.gpu.add rdy[e] += n_e   (lane = local expert, only if n_e > 0)
//     The flush table (how many tasks each flush releases per expert) is built once in the prologue. Flush 0 releases tasks
//     0..t_first, flush k releases task t_first + k; so every K1 task is released exactly once and rdy[e] ends at exactly
//     the number of K1 tasks of expert e (k1_need() recomputes this number from K1's tiling).
//   ACQUIRE (K2, in phase_loop): K2 does NOT execute griddepcontrol.wait. Before it first reads the `inter` rows of a task
//     it polls rdy[e] (wait_ready: ld.acquire.gpu, nanosleep spin, acquire) until it reaches the K1 task count of e; the
//     poll for the next task's expert is issued when the x ring first reads the next task's rows. K2 reads `inter` only through
//     cp.async (a shared-memory ring), after that acquire; the acquire's CCTL.IVALL invalidates L1 so no stale line is used.
//   RESET (K3): K3's first block zeroes rdy after its own griddepcontrol.wait, i.e. after K2 (which read every needed counter
//     value) completed; the next call's K1 is not PDL-launched, so it starts after K3 completed.
//
//   FORWARD PROGRESS (why a polling K2 CTA cannot deadlock): K1 executes griddepcontrol.launch_dependents as its FIRST
//   instruction, before any early return, and waits on nothing (the kernel body keeps the PDL wait of a PDL-launched K1 because
//   the measured binary has it; the host never launches K1 that way - K1 reads `ids` for its routing before that wait).
//   A dependent grid is launched only after every CTA of the primary grid has executed the trigger or exited, so every K1 CTA is
//   resident or finished before the first K2 CTA exists; K2 CTAs then wait only for K1 CTAs that are already running and make
//   progress independently of K2. This holds for any occupancy (if the K1 grid did not fit in one wave, its last CTAs would
//   simply not have triggered and K2 would not launch yet). Two chains on two streams cannot deadlock each other either: a polling
//   CTA only ever waits for running CTAs of its own chain.
//
//   Counter contract for the caller: rdy must be all zero when K1 starts and is zeroed by K3. If a chain is aborted between
//   K1 and K3 (exception, failed launch) the caller must synchronise and zero rdy (muse_moe does, see ops.py: review L1).
//   One rdy buffer serves ONE stream of calls: two chains in flight at once on the same buffer mix their counters (review L2;
//   muse_moe keeps one per workspace and a workspace per stream).
//
// ------------------------------------------------------------------------------------------------------------------------
// REVIEW INVARIANTS (PRESUBMIT_opus_r17fe/r18fb, Kimi r17_fe/r18_fb) that this code must keep:
//   I-1  K1: the last inter STG of a task precedes BAR.SYNC, MEMBAR.ALL.GPU (fence.acq_rel.gpu) and REDG.STRONG.GPU on every path.
//   I-2  K2 (DFL builds): every LDGSTS of `inter` is preceded on every path by LDG.STRONG.GPU + CCTL.IVALL (wait_ready); the
//        griddepcontrol.wait is skipped only when dflow != 0. No inter read goes through ld.global.nc.
//   I-3  K1 triggers dependents first and waits on nothing; K3's counter reset follows its griddepcontrol.wait.
//   I-4  The x ring: cp.async.wait_group 0 + a named barrier over the k-slice group before a slot is refilled (WAR) and read.
//   I-5  Non-DFL K2 builds read inter only after griddepcontrol.wait (ld.global / cp.async after the wait, never .nc).
//   I-6  K3 loads y only after griddepcontrol.wait, through ld.global.cg asm volatile with a memory clobber.
//   I-7  ptxas drops the trailing `(void)ld_acquire_gpu` of wait_ready and keeps its CCTL.IVALL (reviewed, I1: ordering intact);
//        a textbook `while (ld_acquire(p) < need)` loop would be equivalent but changes the SASS that was measured.
//
// Assumptions baked into the geometry (checked by the host, see muse_moe/ops.py): K = N = 4096 for both GEMMs (HD), 32 local
// experts at most, top-k = 8, bs <= 1024 per launch (the host chunks larger batches), 256 threads (8 warps) per CTA.
// ------------------------------------------------------------------------------------------------------------------------
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

// TEST ONLY (tools/dfl_sass_check.py): a build with -DMOE_TEST_FORCE_PDL=<0|1> / -DMOE_TEST_FORCE_DFLOW=<0|1> replaces the two run-time
// flags by constants, so the SASS of one launch mode (PDL-launched K2, dataflow on or off) can be audited without path pruning.
// Undefined in every shipped build, where they expand to the argument fields (the shipped SASS is unchanged, see tools/sass_compare.py).
#ifdef MOE_TEST_FORCE_PDL
#define MOE_ARG_PDL(a) (MOE_TEST_FORCE_PDL)
#else
#define MOE_ARG_PDL(a) ((a).pdl)
#endif
#ifdef MOE_TEST_FORCE_DFLOW
#define MOE_ARG_DFLOW(a) (MOE_TEST_FORCE_DFLOW)
#else
#define MOE_ARG_DFLOW(a) ((a).dflow)
#endif

namespace moe {

constexpr int HD = 4096;    // K of both GEMMs, width of inter and out
constexpr int NSTEP = 64;   // k64 steps per row
constexpr int NSUP = 16;    // k256 super-steps per row
constexpr int NW = 8;       // warps per CTA (all shipped kernels)

// Kernel parameter block. The BYTE LAYOUT is that of the measured board build: members the shipped configurations never read
// are kept (named unused_*) so that the parameter block, and with it the code ptxas generates, is the one that was timed.
struct GemmArgs {
  const int* ids;             // [bs*8] global expert ids
  const uint4* wq;            // codes (repacked, POS13)
  const uint4* wsf;           // E4M3 block scales (repacked)
  const float* gsc;           // [32] tensor scale * 256
  const __nv_bfloat16* x;     // K1: hidden [bs, HD]; K2: inter [bs*8, HD]
  void* out;                  // K1: inter bf16 [bs*8, HD]; K2: y fp32 [bs*8, HD]
  const __nv_bfloat16* zrow;  // HD zeros: x source for padded token slots (keeps every x load unconditional)
  const float* unused_nw;
  float* unused_ssq;
  int bs, lstart, lcount, nrb, pdl;   // pdl: 1 = this kernel was PDL-launched behind a predecessor and must griddepcontrol.wait
  int unused_xpf;
  int pfd;                    // K2: super-steps of the first task prefetched into L2 before the PDL wait (0 = off; shipped: 0)
  int unused_pfm;
  int unused_evf;
  const uint4* unused_pq;
  const uint4* unused_ps;
  int unused_pnrb;
  int unused_pkb;
  int unused_pwhen;
  int unused_fuse;
  int* unused_cnt;
  const float* unused_topw;
  __nv_bfloat16* unused_fout;
  const __nv_bfloat16* unused_nwb;
  unsigned long long* unused_tim;
  int* rdy;                   // DFL: [32] per-local-expert counters of finished K1 tasks (zero between calls)
  int dflow;                  // DFL on (nonzero): K1 releases, K2 acquire-polls instead of griddepcontrol.wait
  int k1nt8, k1adapt, k1nrbg; // K2: K1's tiling -> number of releases each expert gets (k1_need)
  int dfl;                    // K1: lazy flush window (the last dfl tasks of a CTA flush their pending counts)
};

DEV void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" :::); }
DEV void red_relaxed_add(int* p, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
DEV void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
DEV int ld_acquire_gpu(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV int ld_relaxed_gpu(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// DFL acquire. Every lane: returns once *p >= need, through an acquire load that read such a value (the counter only grows
// within a call and every update is an RMW, so the acquire synchronises with every release of that expert). Spins with relaxed
// loads (no L1 invalidation per iteration), one acquire at the end (review I1/I-7: ptxas keeps the CCTL.IVALL of it).
DEV void wait_ready(const int* p, int need) {
#ifdef MOE_TEST_NOPOLL
  return;   // TEST ONLY (negative control of the slow-producer poison test): K2 never waits for K1
#endif
  if (ld_acquire_gpu(p) >= need) return;
  do {
    __nanosleep(128);
  } while (ld_relaxed_gpu(p) < need);
  (void)ld_acquire_gpu(p);
}
// K3: data written by the previous kernel of the PDL chain: volatile asm load, never reordered above griddep_wait()
DEV float4 ld_dep_f4(const float4* p) {
  float4 r;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory");
  return r;
}

// Weight loads: streamed once, bypass L1 allocation. Plain ld.global.nc ...
DEV uint4 ldg_w(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
// ... except K2's prologue loads that are issued before griddepcontrol.wait (PW): weak, not .nc (ptxas sinks .nc loads below the
// wait, which serialised K2's first weight fetch behind K1's completion)
DEV uint4 ldg_w_pre(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
// x loads of the register path (XR = 0): K1 reads the read-only hidden states through ld.global.nc; K2 reads `inter`, written by
// K1 in the PDL chain: only after the wait, through volatile asm with a memory clobber, and not through the non-coherent path.
template <bool NC>
DEV uint4 ldg_xx(const void* p) {
  uint4 r;
  if (NC)
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}

// x ring (XR = 2): 16-byte cp.async into shared memory, L1-allocating (.ca); K2 uses it for `inter` after its acquire (review I2)
DEV void cp_async_x(uint32_t saddr, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(saddr), "l"(g) : "memory");
}
DEV void named_bar(int id, int nthreads) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(nthreads) : "memory"); }
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
DEV uint4 lds128(uint32_t saddr) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(saddr) : "memory");
  return r;
}
DEV void bulk_prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}

DEV void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEV uint32_t hmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

// POS13 layout (see the header): the four BF16 pair registers of one MMA A fragment from one 32-bit word of codes.
// M = 0x81C081C0 (bf16 sign bit 15, exponent bits 8..7, mantissa bit 6, per half)
DEV void dequant13(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t M = 0x81C081C0u;
  a0 = (q << 2) & M;
  a1 = (q << 6) & M;
  a2 = __funnelshift_l(q, q, 12) & M;
  a3 = (q & 0x81808180u) | (__funnelshift_l(q, q, 8) & 0x00400040u);
}

DEV int warp_sum(int v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
DEV int warp_incl_scan(int v) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    int t = __shfl_up_sync(0xffffffffu, v, o);
    if (lane >= o) v += t;
  }
  return v;
}

// s_int layout (shared memory, int)
constexpr int SI_CNT = 0, SI_TOKB = 32, SI_ACTE = 65, SI_ACTTB = 97, SI_NACT = 130, SI_T = 131, SI_ACTW = 132, SI_N = 164;

// Deterministic routing: per local expert the sorted list of pairs p = t*8+s. Same result in every CTA.
//   s_mask[e][token bits]  which tokens route to local expert e;  s_ids8[p] local expert id of pair p (0xFF = not local)
//   s_int: SI_CNT[e] tokens of e, SI_TOKB[e] start of e's list in s_tok, active experts (SI_ACTE), their first task
//   (SI_ACTTB), tile width (SI_ACTW, ADAPT), SI_T total tasks (= tiles * NRBG)
//   s_tok[SI_TOKB[e] + i] = p of the i-th pair of expert e (ascending token order; a token routed twice to e keeps its first slot)
template <int NTHREADS_WARPS>
DEV void build_routing(const int* __restrict__ ids, int bs, int lstart, int lcount, int NTMAX, bool adapt, int NRBG,
                       uint32_t* s_mask, uint8_t* s_ids8, uint16_t* s_tok, int* s_int) {
  constexpr int NW_ = NTHREADS_WARPS;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int MW = (bs + 31) >> 5;
  const int np = bs * 8;
  for (int i = tid; i < 32 * MW; i += NW_ * 32) s_mask[i] = 0u;
  __syncthreads();
  for (int p = tid; p < np; p += NW_ * 32) {
    const int e = __ldg(ids + p) - lstart;
    const bool loc = (unsigned)e < (unsigned)lcount;
    s_ids8[p] = loc ? (uint8_t)e : (uint8_t)0xFF;
    if (loc) {
      const int t = p >> 3;
      atomicOr(&s_mask[e * MW + (t >> 5)], 1u << (t & 31));
    }
  }
  __syncthreads();
  for (int e = warp; e < 32; e += NW_) {
    int c = 0;
    for (int w = lane; w < MW; w += 32) c += __popc(s_mask[e * MW + w]);
    c = warp_sum(c);
    if (lane == 0) s_int[SI_CNT + e] = c;
  }
  __syncthreads();
  if (warp == 0) {
    const int c = s_int[SI_CNT + lane];
    const int incl = warp_incl_scan(c);
    s_int[SI_TOKB + lane] = incl - c;
    if (lane == 31) s_int[SI_TOKB + 32] = incl;
    int w = NTMAX;
    if (adapt) w = min(NTMAX, c <= 8 ? 1 : (c <= 16 ? 2 : 4));
    const int nt = (c + 8 * w - 1) / (8 * w);
    const unsigned act = __ballot_sync(0xffffffffu, c > 0);
    const int idx = __popc(act & ((1u << lane) - 1u));
    const int tincl = warp_incl_scan(nt);
    if (c > 0) {
      s_int[SI_ACTE + idx] = lane;
      s_int[SI_ACTTB + idx] = tincl - nt;
      s_int[SI_ACTW + idx] = w;
    }
    if (lane == 31) {
      const int na = __popc(act);
      s_int[SI_NACT] = na;
      s_int[SI_ACTTB + na] = tincl;
      s_int[SI_T] = tincl * NRBG;
    }
  }
  __syncthreads();
  for (int e = warp; e < 32; e += NW_) {
    if (s_int[SI_CNT + e] == 0) continue;
    int pos = s_int[SI_TOKB + e];
    const uint32_t ee = 0x01010101u * (uint32_t)e;
    for (int w0 = 0; w0 < MW; w0 += 32) {
      const int w = w0 + lane;
      uint32_t m = (w < MW) ? s_mask[e * MW + w] : 0u;
      const int pc = __popc(m);
      const int incl = warp_incl_scan(pc);
      int q = pos + incl - pc;
      while (m) {
        const int b = __ffs(m) - 1;
        m &= m - 1u;
        const int t = w * 32 + b;
        const uint2 v = *reinterpret_cast<const uint2*>(s_ids8 + t * 8);
        const uint32_t mx = __vcmpeq4(v.x, ee), my = __vcmpeq4(v.y, ee);
        const int s = mx ? ((__ffs(mx) - 1) >> 3) : (4 + ((__ffs(my) - 1) >> 3));
        s_tok[q++] = (uint16_t)(t * 8 + s);
      }
      pos += __shfl_sync(0xffffffffu, incl, 31);
    }
  }
  __syncthreads();
}

struct TaskInfo { int e, rbg, tt, tb, cnt, w; };

// DFL (K2): K1 releases expert e gets = its K1 tile count (K1's NT8 / adaptive width rule) x K1 row-block groups
DEV int k1_need(const GemmArgs& a, const int* s_int, int e) {
  const int c = s_int[SI_CNT + e];
  int w = a.k1nt8;
  if (a.k1adapt) w = min(w, c <= 8 ? 1 : (c <= 16 ? 2 : 4));
  return ((c + 8 * w - 1) / (8 * w)) * a.k1nrbg;
}

// the CTA's tl-th task (grid-stride order)
DEV int task_of(int tl, int G) { return (int)blockIdx.x + tl * G; }

DEV TaskInfo decode_task(const int* s_int, int t, int NRBG) {
  const int na = s_int[SI_NACT];
  int lo = 0, hi = na - 1;   // find largest i with acttb[i]*NRBG <= t
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (s_int[SI_ACTTB + mid] * NRBG <= t) lo = mid; else hi = mid - 1;
  }
  TaskInfo ti;
  const int nt = s_int[SI_ACTTB + lo + 1] - s_int[SI_ACTTB + lo];
  const int local = t - s_int[SI_ACTTB + lo] * NRBG;
  ti.rbg = local / nt;
  ti.tt = local - ti.rbg * nt;
  ti.e = s_int[SI_ACTE + lo];
  ti.w = s_int[SI_ACTW + lo];
  ti.tb = s_int[SI_TOKB + ti.e];
  ti.cnt = s_int[SI_CNT + ti.e];
  return ti;
}

DEV uint32_t sel_word(const uint4& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w)); }

// Block scales. Fast path (SFGEN = false): the scale byte is 0 or a positive normal E4M3 (the host checks every scale byte at
// load time); PRMT + IMAD turn it into the BF16 pair {sf * 2^118} directly. SFGEN = true: a 256-entry shared-memory LUT of
// bf16x2 {sf * 2^118, sf * 2^118} for ANY E4M3 byte (subnormals, negative, NaN).
template <bool SFGEN>
DEV void scale2x(uint32_t sw, int cp, const uint32_t* lut, uint32_t& Sg, uint32_t& Sg8) {
  if (SFGEN) {
    Sg = lut[(sw >> (16 * cp)) & 0xFFu];
    Sg8 = lut[(sw >> (16 * cp + 8)) & 0xFFu];
  } else {
    // {b_g, 0, b_g8, 0} -> {S_g, S_g8} with one IMAD, then half-broadcasts (folded into HMUL2 operand selects)
    const uint32_t x = __byte_perm(sw, 0u, cp ? 0x4342u : 0x4140u);
    const uint32_t t = x * 16u + 0x77007700u;
    __nv_bfloat162 tt = *reinterpret_cast<const __nv_bfloat162*>(&t);
    __nv_bfloat162 lo = __low2bfloat162(tt), hi = __high2bfloat162(tt);
    Sg = *reinterpret_cast<uint32_t*>(&lo);
    Sg8 = *reinterpret_cast<uint32_t*>(&hi);
  }
}

// Weight load pipeline: a ring of DSS k256 super-steps (RB row blocks each) in registers; the load cursor runs DSS super-steps
// ahead of the consumer. Weights are in the "fragment order" layout [expert][row block][k64 step][lane][16 B] (codes) and
// [expert][row block][super-step][16 lanes][16 B] (scales).
template <int KS, int RB, int DSS>
struct LoadRing {
  static constexpr int NSS = NSUP / KS;
  static constexpr size_t WSB = (size_t)NSTEP * 32, SSB = (size_t)NSUP * 16;   // next row block
  static constexpr size_t WSTEP = 128, SSTEP = 16;                              // next super-step
  uint4 rc[DSS][RB][4];
  uint4 rs[DSS][RB];
  const uint4* wp;
  const uint4* sp;
  int tl, ss;
  DEV void set_task(const GemmArgs& a, const int* s_int, int tl_, int G, int NRBG, int RBG, int r, int ks, int lane) {
    const TaskInfo ti = decode_task(s_int, task_of(tl_, G), NRBG);
    const size_t blk = (size_t)ti.e * a.nrb + (size_t)((ti.rbg * RBG + r) * RB);
    const int g = lane >> 2, tig = lane & 3;
    wp = a.wq + (blk * NSTEP + (size_t)ks * (NSTEP / KS)) * 32 + lane;
    sp = a.wsf + (blk * NSUP + (size_t)ks * NSS) * 16 + (g * 2 + (tig >> 1));
  }
  DEV void advance(const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks, int lane) {
    wp += WSTEP;
    sp += SSTEP;
    if (++ss == NSS) {
      ss = 0;
      if (++tl < my_nt) set_task(a, s_int, tl, G, NRBG, RBG, r, ks, lane);
    }
  }
  DEV void issue_dyn(int slot, const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks, int lane) {
    if (slot == 0) issue<0>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
    else if (DSS > 1 && slot == 1) issue<(DSS > 1 ? 1 : 0)>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  }
  // PRE: K2 prologue loads (before the PDL wait / the first acquire): weak loads, see ldg_w_pre
  template <int SLOT, bool PRE = false>
  DEV void issue(const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks, int lane) {
    constexpr size_t WS = WSB, SS = SSB;
#pragma unroll
    for (int b = 0; b < RB; b++) {
      if (PRE) {
        rc[SLOT][b][0] = ldg_w_pre(wp + b * WS);
        rc[SLOT][b][1] = ldg_w_pre(wp + b * WS + 32);
        rc[SLOT][b][2] = ldg_w_pre(wp + b * WS + 64);
        rc[SLOT][b][3] = ldg_w_pre(wp + b * WS + 96);
        rs[SLOT][b] = ldg_w_pre(sp + b * SS);
      } else {
        rc[SLOT][b][0] = ldg_w(wp + b * WS);
        rc[SLOT][b][1] = ldg_w(wp + b * WS + 32);
        rc[SLOT][b][2] = ldg_w(wp + b * WS + 64);
        rc[SLOT][b][3] = ldg_w(wp + b * WS + 96);
        rs[SLOT][b] = ldg_w(sp + b * SS);
      }
    }
    advance(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  }
};

// x row pointers (lane's 8-element column offset included) for a task's NTS tile slots; padded -> zero row.
template <int NTS, bool GATED>
DEV void setup_xp(const GemmArgs& a, const uint16_t* s_tok, const TaskInfo& ti, int lane, const __nv_bfloat16* (&xp)[NTS]) {
  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int n = 0; n < NTS; n++) {
    const int idx = ti.tt * 8 * ti.w + n * 8 + g;
    const __nv_bfloat16* ptr = a.zrow + tig * 8;
    if (n < ti.w && idx < ti.cnt) {
      const int p = s_tok[ti.tb + idx];
      ptr = a.x + (size_t)(GATED ? (p >> 3) : p) * HD + tig * 8;
    }
    xp[n] = ptr;
  }
}

// One task: W n-tiles of 8 tokens (W <= NTS = the kernel's NT8) x the task's row blocks, over this warp's k-slice.
//   XR = 2: the x rows come through a 2-slot shared-memory ring filled by cp.async (one super-step ahead, the chunks j % RBG == r
//           of every tile by each warp of the k-slice group); XR = 0: x chunks prefetched one k32 chunk ahead in registers.
//   DFL (K2 only): polls the next task's expert when the ring first reads the next task's rows.
template <int W, int NTS, int KS, int RB, int DSS, bool GATED, bool SFGEN, int XR, bool DFL>
DEV void task_body(const GemmArgs& a, const int* s_int, const uint16_t* s_tok, float* s_red, const uint32_t* s_lut,
                   LoadRing<KS, RB, DSS>& ring, const TaskInfo& ti, int tl, int my_nt, int G, int NRBG, int r, int ks,
                   int lane, const __nv_bfloat16* const (&xp)[NTS], const __nv_bfloat16* const (&xpn)[NTS],
                   uint4 (&xc)[NTS], uint32_t xring) {
  static_assert(XR == 0 || XR == 2, "x path: registers (0) or the shared-memory ring (2)");
  constexpr int RBG = NW / KS;
  constexpr int NSS = NSUP / KS;
  constexpr int TT = W * 8;
  constexpr int XSL = 2;   // x ring slots (lookahead of one super-step)
  const int g = lane >> 2, tig = lane & 3;
  const int total = my_nt * NSS;
  const int rb0 = (ti.rbg * RBG + r) * RB;
  float acc[RB][W][4];
#pragma unroll
  for (int b = 0; b < RB; b++)
#pragma unroll
    for (int n = 0; n < W; n++) acc[b][n][0] = acc[b][n][1] = acc[b][n][2] = acc[b][n][3] = 0.f;
  const int c_begin = ks * NSS * 8;
  int cabs = c_begin;
  constexpr int UNR = DSS;   // super-steps unrolled per iteration: the register ring has compile-time slots
  static_assert(NSS % UNR == 0, "unrolled super-steps must divide the k-slice");
  for (int ss0 = 0; ss0 < NSS; ss0 += UNR) {
#pragma unroll
    for (int i = 0; i < UNR; i++) {
      uint4 wv4[RB][4], sc[RB];
#pragma unroll
      for (int b = 0; b < RB; b++) {
        wv4[b][0] = ring.rc[i % DSS][b][0]; wv4[b][1] = ring.rc[i % DSS][b][1];
        wv4[b][2] = ring.rc[i % DSS][b][2]; wv4[b][3] = ring.rc[i % DSS][b][3];
        sc[b] = ring.rs[i % DSS][b];
      }
      if (tl * NSS + ss0 + i + DSS < total) ring.issue_dyn(i % DSS, a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
      const __nv_bfloat16* xs[W];
#pragma unroll
      for (int n = 0; n < W; n++) xs[n] = xp[n] + cabs * 32;
      const bool last_ss = (ss0 + i == NSS - 1);   // then chunk 7 prefetches the next task's chunk 0
      const int xsg = tl * NSS + ss0 + i;            // this warp's super-step index over its tasks (x ring slot)
      if (DFL && !GATED && MOE_ARG_DFLOW(a) && tl + 1 < my_nt) {   // DFL: the next task's inter rows are read from here on
        const bool first_x = (XR > 0) ? (ss0 + i + XSL - 1 == NSS) : last_ss;
        if (first_x) {
          const int pe = decode_task(s_int, task_of(tl + 1, G), NRBG).e;
          if (pe != ti.e) wait_ready(a.rdy + pe, k1_need(a, s_int, pe));   // same expert: acquired already
        }
      }
      if constexpr (XR > 0) {
        // this super-step's copies (all RBG warps of the k-slice group) landed; the oldest slot is free
        cp_wait<XSL - 2>();
#ifndef MOE_TEST_NO_XRING_BARRIER   // TEST ONLY: racecheck positive control (the barrier makes the ring's slot reuse race-free)
        named_bar(1 + ks, RBG * 32);
#endif
        // super-step xsg + 1 into slot (xsg + 1) % 2: the chunks j % RBG == r of every tile
        const int ahead = ss0 + i + XSL - 1;   // super-step index inside this task (>= NSS: the next task)
        const uint32_t nsl = xring + (uint32_t)(((xsg + XSL - 1) % XSL) * NTS * 4096) + (uint32_t)lane * 16u;
        if (ahead < NSS) {
#pragma unroll
          for (int n = 0; n < W; n++)
#pragma unroll
            for (int j = 0; j < 8; j++)
              if (j % RBG == r) cp_async_x(nsl + n * 4096 + j * 512, xs[n] + ((XSL - 1) * 8 + j) * 32);
        } else if (tl + 1 < my_nt) {
#pragma unroll
          for (int n = 0; n < NTS; n++)
#pragma unroll
            for (int j = 0; j < 8; j++)
              if (j % RBG == r) cp_async_x(nsl + n * 4096 + j * 512, xpn[n] + (c_begin + (ahead - NSS) * 8 + j) * 32);
        }
        cp_commit();
      }
      const uint32_t csl = xring + (uint32_t)((xsg % XSL) * NTS * 4096) + (uint32_t)lane * 16u;
#pragma unroll
      for (int cc = 0; cc < 8; cc++) {
        uint4 xv[W];
        if constexpr (XR > 0) {
#pragma unroll
          for (int n = 0; n < W; n++) xv[n] = lds128(csl + n * 4096 + cc * 512);
        } else {
#pragma unroll
          for (int n = 0; n < W; n++) xv[n] = xc[n];
        }
        // register path: refill this slot with chunk cc + 1 (past the task's k-range: the next task's first chunk)
        if constexpr (XR == 0) {
          if (cc + 1 < 8 || !last_ss) {
#pragma unroll
            for (int n = 0; n < W; n++) xc[n] = ldg_xx<GATED>(xs[n] + (cc + 1) * 32);
          } else {
#pragma unroll
            for (int n = 0; n < NTS; n++) xc[n] = ldg_xx<GATED>(xpn[n] + (c_begin + cc + 1 - 8) * 32);
          }
        }
#pragma unroll
        for (int b = 0; b < RB; b++) {
          const uint32_t sw = sel_word(sc[b], cc >> 1);
          uint32_t Sg, Sg8;
          scale2x<SFGEN>(sw, cc & 1, s_lut, Sg, Sg8);
          const uint4 wv = wv4[b][cc >> 1];
#pragma unroll
          for (int j = 0; j < 2; j++) {
            const uint32_t q = sel_word(wv, (cc & 1) * 2 + j);
            uint32_t a0, a1, a2, a3;
            dequant13(q, a0, a1, a2, a3);
            a0 = hmul2(a0, Sg);
            a2 = hmul2(a2, Sg);
            a1 = hmul2(a1, Sg8);
            a3 = hmul2(a3, Sg8);
#pragma unroll
            for (int n = 0; n < W; n++)
              mma16816(acc[b][n], a0, a1, a2, a3, j ? xv[n].z : xv[n].x, j ? xv[n].w : xv[n].y);
          }
        }
      }
      cabs += 8;
    }
  }
  // ---- reduction over k-slices (buffer sized for the widest tile; parity double-buffered)
  if (KS > 1) {
    constexpr int RED_PER = (KS - 1) * RBG * RB * NTS * 4 * 32;   // sized for the widest tile (NTS)
    float* red = s_red + (tl & 1) * RED_PER;
    if (ks > 0) {
#pragma unroll
      for (int b = 0; b < RB; b++)
#pragma unroll
        for (int n = 0; n < W; n++)
#pragma unroll
          for (int v = 0; v < 4; v++)
            red[(((((ks - 1) * RBG + r) * RB + b) * NTS + n) * 4 + v) * 32 + lane] = acc[b][n][v];
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int k2 = 1; k2 < KS; k2++)
#pragma unroll
        for (int b = 0; b < RB; b++)
#pragma unroll
          for (int n = 0; n < W; n++)
#pragma unroll
            for (int v = 0; v < 4; v++)
              acc[b][n][v] += red[(((((k2 - 1) * RBG + r) * RB + b) * NTS + n) * 4 + v) * 32 + lane];
    }
  }
  // ---- epilogue (k-slice 0): K1 stores silu(gate) * up as BF16 [pair, 4096]; K2 stores y as FP32 [pair, 4096]
  if (ks == 0) {
#ifdef MOE_TEST_SLOW_STORES
    // TEST ONLY: warps != 0 of every 3rd K1 CTA store their inter rows 80 us late (the flush's CTA barrier must hold warp 0's release back)
    if (DFL && GATED && MOE_ARG_DFLOW(a) && (threadIdx.x >> 5) != 0 && (blockIdx.x % 3) == 1)
      for (int q = 0; q < 4; q++) __nanosleep(20000);
#endif
    const float gs = a.gsc[ti.e];
#pragma unroll
    for (int n = 0; n < W; n++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int idx = ti.tt * TT + n * 8 + 2 * tig + h;
        if (idx < ti.cnt) {
          const int p = s_tok[ti.tb + idx];
#pragma unroll
          for (int b = 0; b < RB; b++) {
            const int rb = rb0 + b;
            if (GATED) {
              const float gt = acc[b][n][h] * gs, up = acc[b][n][2 + h] * gs;
              const float v = gt / (1.f + __expf(-gt)) * up;
              reinterpret_cast<__nv_bfloat16*>(a.out)[(size_t)p * HD + rb * 8 + g] = __float2bfloat16_rn(v);
            } else {
              float* y = reinterpret_cast<float*>(a.out) + (size_t)p * HD + rb * 16 + g;
              y[0] = acc[b][n][h] * gs;
              y[8] = acc[b][n][2 + h] * gs;
            }
          }
        }
      }
    }
  }
}

template <int KS, int RB, int DSS, bool PRE>
DEV void phase_start(LoadRing<KS, RB, DSS>& ring, const GemmArgs& a, const int* s_int, int my_nt, int NRBG, int lane) {
  constexpr int RBG = NW / KS, NSS = NSUP / KS;
  const int warp = threadIdx.x >> 5, r = warp % RBG, ks = warp / RBG, G = gridDim.x;
  ring.tl = 0;
  ring.ss = 0;
  ring.set_task(a, s_int, 0, G, NRBG, RBG, r, ks, lane);
  const int total = my_nt * NSS;
  if (0 < total) ring.template issue<0, PRE>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  if (DSS > 1 && 1 < total) ring.template issue<(DSS > 1 ? 1 : 0), PRE>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
}

template <int KS, int RB, int NT8, int DSS, bool GATED, bool SFGEN, bool ADAPT, int XR, bool DFL>
DEV void phase_loop(LoadRing<KS, RB, DSS>& ring, const GemmArgs& a, const int* s_int, const uint16_t* s_tok, float* s_red,
                    const uint32_t* s_lut, int my_nt, int NRBG, int lane, uint32_t xring) {
  constexpr int RBG = NW / KS, NSS = NSUP / KS;
  const int warp = threadIdx.x >> 5, r = warp % RBG, ks = warp / RBG, G = gridDim.x;
  const __nv_bfloat16* xp[NT8];
  {
    const TaskInfo t0 = decode_task(s_int, task_of(0, G), NRBG);
    setup_xp<NT8, GATED>(a, s_tok, t0, lane, xp);
  }
  if (DFL && !GATED && MOE_ARG_DFLOW(a)) {   // DFL: the x prologue below reads the first task's inter rows
    const TaskInfo t0 = decode_task(s_int, task_of(0, G), NRBG);
    wait_ready(a.rdy + t0.e, k1_need(a, s_int, t0.e));
  }
  uint4 xc[NT8];
  if constexpr (XR > 0) {   // x ring: super-step 0 of the first task into slot 0 (NSS >= 2)
    constexpr int XSL = 2;
    static_assert(NSS >= XSL - 1, "x ring prologue stays inside the first task");
    const int c_begin = ks * NSS * 8;
#pragma unroll
    for (int q = 0; q < XSL - 1; q++) {
      const uint32_t sl = xring + (uint32_t)(q * NT8 * 4096) + (uint32_t)lane * 16u;
#pragma unroll
      for (int n = 0; n < NT8; n++)
#pragma unroll
        for (int j = 0; j < 8; j++)
          if (j % RBG == r) cp_async_x(sl + n * 4096 + j * 512, xp[n] + (c_begin + q * 8 + j) * 32);
      cp_commit();
    }
  } else {
    const int c_begin = ks * NSS * 8;
#pragma unroll
    for (int n = 0; n < NT8; n++) xc[n] = ldg_xx<GATED>(xp[n] + c_begin * 32);
  }
  for (int tl = 0; tl < my_nt; tl++) {
    const TaskInfo ti = decode_task(s_int, task_of(tl, G), NRBG);
#ifdef MOE_TEST_SLOW_PRODUCER
    // TEST ONLY (slow-producer poison test): every 5th K1 CTA sleeps 40 us before each task, so other CTAs finish their experts
    // first, K2 CTAs start in the freed slots and must wait for the late experts through the counters
    if (DFL && GATED && MOE_ARG_DFLOW(a) && (blockIdx.x % 5) == 2) __nanosleep(40000);
#endif
    const __nv_bfloat16* xpn[NT8];
    if (tl + 1 < my_nt) {
      const TaskInfo tn = decode_task(s_int, task_of(tl + 1, G), NRBG);
      setup_xp<NT8, GATED>(a, s_tok, tn, lane, xpn);
    } else {
#pragma unroll
      for (int n = 0; n < NT8; n++) xpn[n] = a.zrow + (lane & 3) * 8;
    }
    if (!ADAPT || NT8 == 1) {
      task_body<NT8, NT8, KS, RB, DSS, GATED, SFGEN, XR, DFL>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc, xring);
    } else if (ti.w == 1) {
      task_body<1, NT8, KS, RB, DSS, GATED, SFGEN, XR, DFL>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc, xring);
    } else if (NT8 >= 4 && ti.w == 4) {
      task_body<(NT8 >= 4 ? 4 : 1), NT8, KS, RB, DSS, GATED, SFGEN, XR, DFL>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc, xring);
    } else {
      task_body<(NT8 >= 2 ? 2 : 1), NT8, KS, RB, DSS, GATED, SFGEN, XR, DFL>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc, xring);
    }
#pragma unroll
    for (int n = 0; n < NT8; n++) xp[n] = xpn[n];
    if (DFL && GATED && MOE_ARG_DFLOW(a)) {   // DFL RELEASE: lazy flush in the CTA's last a.dfl tasks (CTA-uniform)
      const int t_first = max(my_nt - min(max(a.dfl, 1), NW), 0);
      if (tl >= t_first) {
#ifndef MOE_TEST_NO_FLUSH_BARRIER
        __syncthreads();   // every warp's inter stores of tasks 0 .. tl precede warp 0's fence
#endif       // (TEST ONLY: MOE_TEST_NO_FLUSH_BARRIER removes the barrier - negative control, warp 0 may release before other warps stored)
        if (threadIdx.x < 32) {
          const int* s_cnt = reinterpret_cast<const int*>(
              (reinterpret_cast<size_t>(reinterpret_cast<const uint8_t*>(s_tok + ((a.bs * 8 + 7) & ~7)) + a.bs * 8) + 15) & ~(size_t)15);
          const int c = s_cnt[(tl - t_first) * 32 + lane];
          fence_acq_rel_gpu();
          if (c) red_relaxed_add(a.rdy + lane, c);
        }
      }
    }
  }
}

template <bool SFGEN>
DEV void init_lut(uint32_t* s_lut, int nthreads) {
  if (SFGEN) {
    for (int b = threadIdx.x; b < 256; b += nthreads) {
      const __nv_fp8_e4m3 f = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
      const float v = float(f) * __int_as_float((118 + 127) << 23);  // exact 2^118
      const __nv_bfloat16 h = __float2bfloat16_rn(v);
      const uint32_t u = *reinterpret_cast<const unsigned short*>(&h);
      s_lut[b] = u | (u << 16);
    }
  }
}

// K1 (GATED) and K2 (!GATED): the grouped GEMM kernel. All launches use 256 threads (NW = 8 warps).
//   KS   k-slices (warps split K: KS slices x RBG = NW / KS row-block groups);  RB  16-row blocks per warp
//   NT8  tile width in 8-token units; ADAPT: per expert width min(NT8, {1, 2, 4} by its token count) - "16-token tiles"
//   DSS  weight prefetch depth in k256 super-steps (register ring)
//   XR   0: x chunks in registers, 2: x through the shared-memory cp.async ring
//   PW   (K2) the prologue weight loads are issued above the PDL wait with weak loads
//   DFL  dataflow build: K1 releases / K2 acquire-polls the per-expert counters (a.dflow selects it at run time)
//   MINB register cap (65536 / (256 * MINB)), i.e. CTAs per SM the build is meant for
template <int KS, int RB, int NT8, int DSS, bool GATED, int MINB, bool SFGEN, bool ADAPT, int XR, bool PW, bool DFL>
__global__ void __launch_bounds__(NW * 32, MINB) gemm_kernel(GemmArgs a) {
  constexpr int RBG = NW / KS;
  constexpr int NSS = NSUP / KS;
  static_assert(DSS >= 1 && NSS % DSS == 0, "DSS must divide NSS");
  extern __shared__ __align__(16) unsigned char smem[];
  griddep_launch();   // FIRST instruction: DFL forward progress (header)
  const int bs = a.bs;
  const int MW = (bs + 31) >> 5;
  int* s_int = reinterpret_cast<int*>(smem);
  uint32_t* s_lut = reinterpret_cast<uint32_t*>(smem + SI_N * 4);
  float* s_red = reinterpret_cast<float*>(smem + SI_N * 4 + (SFGEN ? 1024 : 0));
  constexpr int RED_PER = (KS > 1) ? (KS - 1) * RBG * RB * NT8 * 4 * 32 : 0;
  uint32_t* s_mask = reinterpret_cast<uint32_t*>(s_red + 2 * RED_PER);
  uint16_t* s_tok = reinterpret_cast<uint16_t*>(s_mask + 32 * MW);
  uint8_t* s_ids8 = reinterpret_cast<uint8_t*>(s_tok + ((bs * 8 + 7) & ~7));
  // s_flag: [NW * 32 + 4] ints. K1 DFL: the flush table (counts of tasks to release, per flush and expert), read by warp 0 only
  int* s_flag = reinterpret_cast<int*>(smem + ((reinterpret_cast<size_t>(s_ids8 + bs * 8) - reinterpret_cast<size_t>(smem) + 15) & ~(size_t)15));
  // s_scratch: [NW * 8 + 8] floats, unused by the shipped configurations (the board build's fused-combine reduction area); kept so the
  // shared-memory layout and footprint are the measured ones. The x ring starts behind it.
  float* s_scratch = reinterpret_cast<float*>(s_flag + NW * 32 + 4);
  const int NRBG = a.nrb / (RBG * RB);
  init_lut<SFGEN>(s_lut, NW * 32);
  build_routing<NW>(a.ids, bs, a.lstart, a.lcount, NT8, ADAPT, NRBG, s_mask, s_ids8, s_tok, s_int);
  const int T = s_int[SI_T];
  const int G = gridDim.x;
  int my_nt = (T > (int)blockIdx.x) ? (T - (int)blockIdx.x + G - 1) / G : 0;
  if (DFL && GATED && MOE_ARG_DFLOW(a) && threadIdx.x < 32) {
    // DFL flush table: lane = local expert: per flush k (k < NW, inside the NW * 32 + 4 flag ints) the number of this CTA's
    // tasks of that expert it releases (k = 0: tasks 0 .. t_first; k > 0: task t_first + k). Read by warp 0 only.
    const int t_first = max(my_nt - min(max(a.dfl, 1), NW), 0);
    int c = 0;
    for (int t = 0; t <= t_first && t < my_nt; t++)
      c += (decode_task(s_int, task_of(t, G), NRBG).e == (int)threadIdx.x) ? 1 : 0;
    s_flag[threadIdx.x] = c;
    for (int t = t_first + 1; t < my_nt; t++)
      s_flag[(t - t_first) * 32 + threadIdx.x] = (decode_task(s_int, task_of(t, G), NRBG).e == (int)threadIdx.x) ? 1 : 0;
  }
  if (my_nt == 0) return;
  const int lane = threadIdx.x & 31;
  LoadRing<KS, RB, DSS> ring;
  uint32_t xring = 0;
  if constexpr (XR > 0) {
    size_t off = ((reinterpret_cast<size_t>(s_scratch + NW * 8 + 8) - reinterpret_cast<size_t>(smem) + 15) & ~(size_t)15);
    // XR 2: one ring (2 slots) per k-slice group (warp / RBG)
    xring = (uint32_t)__cvta_generic_to_shared(smem + off) + (uint32_t)((int)(threadIdx.x >> 5) / RBG * 2 * NT8 * 4096);
  }
  phase_start<KS, RB, DSS, PW>(ring, a, s_int, my_nt, NRBG, lane);
  if constexpr (!GATED) {
    // K2 only, run-time off in every shipped configuration (a.pfd = 0): before the PDL wait, lane 0 of each warp bulk-prefetches the next
    // a.pfd super-steps of its first task (weights only, never K1's output) into L2. Kept because it is part of the measured kernels.
    if (MOE_ARG_PDL(a) && a.pfd > 0 && lane == 0 && ring.tl == 0) {
      using RT = LoadRing<KS, RB, DSS>;
      const int n = min(a.pfd, NSS - ring.ss);
      if (n > 0) {
#pragma unroll
        for (int b = 0; b < RB; b++) {
          bulk_prefetch_l2(ring.wp + b * RT::WSB, (uint32_t)n * 2048u);
          bulk_prefetch_l2(ring.sp + b * RT::SSB, (uint32_t)n * 256u);
        }
      }
    }
  }
  // PDL wait. K1: pdl == 0 in the shipped table (K1 is launched without the programmatic attribute). K2: waits for K1's completion
  // unless it is a DFL K2, which polls the per-expert counters instead (K2 DFL + dflow != 0 never executes griddepcontrol.wait).
  if (MOE_ARG_PDL(a) && !(DFL && !GATED && MOE_ARG_DFLOW(a))) griddep_wait();
  phase_loop<KS, RB, NT8, DSS, GATED, SFGEN, ADAPT, XR, DFL>(ring, a, s_int, s_tok, s_red, s_lut, my_nt, NRBG, lane, xring);
}

// 4 BF16 norm weights -> (1 + w) in FP32
DEV float4 nw1p4(uint2 raw) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 a = __bfloat1622float2(h[0]), b = __bfloat1622float2(h[1]);
  return make_float4(1.f + a.x, 1.f + a.y, 1.f + b.x, 1.f + b.y);
}

// K3: one CTA per token, 512 threads x 8 elements. out[t] = sum over t's distinct local experts of (sum of their gate weights)
// * z * rsqrt(mean(z^2) + eps), z = y * (1 + w). Always PDL-launched behind K2 (griddepcontrol.wait is a no-op otherwise).
// rdy != nullptr: DFL chain, K3 zeroes the counters for the next call (after K2 completed).
__global__ void __launch_bounds__(512) combine_kernel(const int* __restrict__ ids, const float* __restrict__ topw,
                                                      const float* __restrict__ y, const __nv_bfloat16* __restrict__ nw,
                                                      __nv_bfloat16* __restrict__ out, int lstart, int lcount,
                                                      int* __restrict__ rdy) {
  __shared__ float s_red[16][8];
  __shared__ float s_fin[8];
  const int t = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int lid[8], ex[8];
  float gw[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    const int e = __ldg(ids + t * 8 + s) - lstart;
    ex[s] = e;
    lid[s] = ((unsigned)e < (unsigned)lcount) ? 1 : 0;
    gw[s] = 0.f;
  }
  // a local expert repeated in one token's slots has one y row (its first slot's): credit all its gate weights there
#pragma unroll
  for (int s = 0; s < 8; s++) {
    if (lid[s]) {
      const float g = __ldg(topw + t * 8 + s);
      bool first = true;
#pragma unroll
      for (int s2 = 0; s2 < s; s2++) {
        if (first && lid[s2] && ex[s2] == ex[s]) {
          gw[s2] += g;
          first = false;
        }
      }
      if (first) gw[s] += g;
      else lid[s] = 0;
    }
  }
  // nw is the BF16 post_norm_w as given (BF16 weights stay BF16); 1 + w is formed here in FP32
  const uint4 nraw = __ldg(reinterpret_cast<const uint4*>(nw) + tid);
  const float4 n0 = nw1p4(make_uint2(nraw.x, nraw.y));
  const float4 n1 = nw1p4(make_uint2(nraw.z, nraw.w));
  griddep_wait();
  if (rdy != nullptr && t == 0 && tid < 32) rdy[tid] = 0;   // DFL: counters back to zero for the next call
  float z[8][8];
  float ss[8];
  // every y load first (volatile asm after griddep_wait: never hoisted above it, all 16 issued back to back)
#pragma unroll
  for (int s = 0; s < 8; s++) {
    float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0;
    if (lid[s]) {
      const float4* yp = reinterpret_cast<const float4*>(y + ((size_t)t * 8 + s) * HD) + tid * 2;
      v0 = ld_dep_f4(yp);
      v1 = ld_dep_f4(yp + 1);
    }
    z[s][0] = v0.x; z[s][1] = v0.y; z[s][2] = v0.z; z[s][3] = v0.w;
    z[s][4] = v1.x; z[s][5] = v1.y; z[s][6] = v1.z; z[s][7] = v1.w;
  }
#pragma unroll
  for (int s = 0; s < 8; s++) {
    z[s][0] *= n0.x; z[s][1] *= n0.y; z[s][2] *= n0.z; z[s][3] *= n0.w;
    z[s][4] *= n1.x; z[s][5] *= n1.y; z[s][6] *= n1.z; z[s][7] *= n1.w;
    ss[s] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss[s] += z[s][i] * z[s][i];
  }
#pragma unroll
  for (int s = 0; s < 8; s++) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], o);
  }
  if (lane == 0) {
#pragma unroll
    for (int s = 0; s < 8; s++) s_red[warp][s] = ss[s];
  }
  __syncthreads();
  if (warp == 0) {
    const int s = lane & 7;
    float v = 0.f;
    for (int w = lane >> 3; w < 16; w += 4) v += s_red[w][s];
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    if (lane < 8) s_fin[s] = rsqrtf(v * (1.f / HD) + 1e-8f);
  }
  __syncthreads();
  float o[8];
#pragma unroll
  for (int i = 0; i < 8; i++) o[i] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; s++) {
    if (lid[s]) {
      const float f = gw[s] * s_fin[s];
#pragma unroll
      for (int i = 0; i < 8; i++) o[i] += f * z[s][i];
    }
  }
  uint4 pk;
  __nv_bfloat162 b0 = __floats2bfloat162_rn(o[0], o[1]), b1 = __floats2bfloat162_rn(o[2], o[3]);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(o[4], o[5]), b3 = __floats2bfloat162_rn(o[6], o[7]);
  pk.x = *reinterpret_cast<uint32_t*>(&b0); pk.y = *reinterpret_cast<uint32_t*>(&b1);
  pk.z = *reinterpret_cast<uint32_t*>(&b2); pk.w = *reinterpret_cast<uint32_t*>(&b3);
  reinterpret_cast<uint4*>(out + (size_t)t * HD)[tid] = pk;
}

}  // namespace moe
