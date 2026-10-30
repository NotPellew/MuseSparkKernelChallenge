"""U01 "V3p" falsifier kernel: the feed probe's V3 weight stream (fp_stream.py 97e6ea4a, unchanged on disk; its helpers
su32 / mwait / issue are reused as source text) plus a JOB-LOCAL END-GAME POOL.

Per CTA the unit list is [A units..., B units...] (c1b's traced order). With the pool ON the last E units of each CTA and
phase are taken out of the CTA's static row and put in the pool of the CTA's job (job = (phase, expert of the CTA's last
unit of that phase); mode "phase" = one pool per phase for all CTAs = the cross-job rider). After its static units of a
phase the producer lane claims pool units with ONE atomicAdd in flight (the next claim is issued right after the previous
unit's TMA, before the ring-slot wait), until a claim returns idx >= size. Every participant of a pool makes exactly one
failing claim; the one that gets idx == size + ncta - 1 resets the counter (self-reset, graph replays need no memset).
Pool tables are read-only; each CTA copies its two pool tables to smem in the prologue (before the existing __syncthreads),
so a claim costs one L2 atomic round trip and no dependent load.
The number of units a CTA consumes is dynamic: after its last unit the producer writes `tot` to smem and completes the
next slot's full barrier with a bare arrive (sentinel); consumers stop when i == tot.
POOL OFF (all jobs -1): same kernel, static row = the whole V3 list (A/A control for the structure change).

ST modes: 0 = none (event time); 2 = stamps only, NO ulog (the DECISION arms: V3s-Ps then compares kernels with the same write-only stamp
traffic, review 2026-10-30); 1 = stamps + ulog (the exactly-once multiset check arms Pc / Xc, never used for the decision).
Stamps (ST != 0; stp[b * 32 + k], ns, globaltimer, write-only, same layout as stp_stream.py where it overlaps):
 0 start, 8 first unit landed, 9 last A unit landed (dynamic A end), 13 last unit landed, 5 exit;
 10 producer: last static A unit issued, 11 producer: A pool exhausted (failing claim seen) / = 10 when no A pool,
 12 producer: last static B unit issued, 14 producer: B pool exhausted, 21 / 22 units claimed from the A / B pool,
 15 / 16 A and 17 / 18 B: issue / result time of the failing (last) claim = the atomic round trip the end-game pays,
 23 units consumed, 24 dynamic A units, 25 / 26 = 1 when the failing claim of phase A / B is the EARLY claim (issued before the last static
 slot wait: its 15..18 round trip then includes that slot wait + TMA issue, overstated; analysis drops it).
 ST == 1 only: ulog[b * ULOG + i] = address of unit i that CTA b issued (equivalence check).
Built for sm_90a on the box (sm_120 locally: same PTX, iteration only)."""
import hashlib
import os
import sys

import torch
from torch.utils.cpp_extension import load_inline

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FPDIR = os.path.join(ROOT, "dev", "probes", "feed_probe_2026-10-29")
FPS_MD5 = "97e6ea4a127e89e049fd6b94cc3e2285"
sys.path.insert(0, FPDIR)
import fp_stream  # noqa: E402

assert hashlib.md5(open(fp_stream.__file__, "rb").read()).hexdigest() == FPS_MD5, "fp_stream.py changed"
UNIT_BYTES = fp_stream.UNIT_BYTES
PCAP = 272     # pool table entries per pool (header 2 + addresses): phase-global pool = E * 132 CTAs = 264 + 2 <= 272
TLCAP = 320    # per-CTA unit stamps (smem); ULOG = 384 (H200 units per CTA ~ 180; sm_120 ~ 170)
ULOG = 384
PSTRIDE = 272
CNT0 = 2048    # ctr[0 .. CNT0): claim counters; ctr[CNT0 + b]: units CTA b consumed (host sums it per replay)


def _src():
    t = fp_stream.CUDA_SRC
    k = t.index("template <int NS, int L2H>\n__global__")
    prefix = t[:k]   # namespace fps { UNIT, NCW, NTH, su32, mwait, issue<NS, L2H> }
    kern = r'''
__device__ __forceinline__ unsigned long long gt() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
// gt() with a memory clobber: the claim round-trip stamps must not move across the atomic
__device__ __forceinline__ unsigned long long gtm() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t) :: "memory");
  return t;
}
constexpr int PCAP = ''' + str(PCAP) + r''';
constexpr int TLCAP = ''' + str(TLCAP) + r''';
constexpr int ULOGC = ''' + str(ULOG) + r''';
constexpr int CNT0 = ''' + str(CNT0) + r''';   // ctr[0 .. CNT0) = claim counters (one per job); ctr[CNT0 + b] = units CTA b consumed in this replay (all ST modes)

// row[0] = n | nAs << 16 | (jobA + 1) << 32 | (jobB + 1) << 48 (n static units, nAs of them phase A, job -1 = no pool): ONE cold load
// of the same 128 B line as the first NS addresses, as fp_stream. ptab row j = [size, ncta, addr_0 ...], stride pstride.
template <int NS, int L2H, int ST>
__global__ void __launch_bounds__(NTH, 1) v3p_stream(const unsigned long long* __restrict__ tab, int stride,
                                                     uint4* __restrict__ sink, unsigned long long* __restrict__ stp,
                                                     unsigned long long* __restrict__ ulog,
                                                     const unsigned long long* __restrict__ ptab, int pstride,
                                                     int* __restrict__ ctr) {
  extern __shared__ __align__(128) unsigned char sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + NS * UNIT);
  uint64_t* empty = full + NS;
  uint64_t* pready = empty + NS;                                                 // pool tables landed in smem (bulk copy complete_tx)
  unsigned long long* psA = reinterpret_cast<unsigned long long*>(pready + 2);   // pool tables, PCAP entries each, 16 B aligned
  unsigned long long* psB = psA + PCAP;
  unsigned long long* tl = psB + PCAP;                                           // per-unit landing stamps (ST)
  volatile int* vtot = reinterpret_cast<volatile int*>(tl + TLCAP);              // [0] tot, [1] dynamic A end
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (ST && tid == 0) stp[blockIdx.x * 32 + 0] = gt();
  const unsigned long long* row = tab + (size_t)blockIdx.x * stride;  // [n, a_0, a_1, ...], 128 B aligned
  const unsigned long long hdr = row[0];
  const int n = (int)(hdr & 0xffffu), nAs = (int)((hdr >> 16) & 0xffffu);
  const int jobA = (int)((hdr >> 32) & 0xffffu) - 1, jobB = (int)(hdr >> 48) - 1;
  unsigned long long pre[NS];  // the first NS addresses: independent of n, same line (as fp_stream)
#pragma unroll
  for (int s = 0; s < NS; ++s) pre[s] = tid == 0 ? row[1 + s] : 0ull;
  if (tid == 0) {
    for (int s = 0; s < NS; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(su32(full + s)));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(su32(empty + s)), "r"(NCW));
    }
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(su32(pready)));
    vtot[0] = 0x7fffffff;
    vtot[1] = 0x7fffffff;
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  uint4 acc = make_uint4(0u, 0u, 0u, 0u);
  if (warp == 0) {
    if (lane == 0) {
      int i = 0;                       // units issued so far
      bool pw = false, tabs = false;
      // the pool tables go to smem by two bulk copies on pready, issued right after the FIRST unit (not on the first-landing
      // path; a divergent lane-copy loop in this warp would stall the producer lane, measured +6 us locally); the producer
      // needs them ~100 us later, when its first phase ends. Issued lazily before the first wait too (a CTA with no static unit).
      auto issue_tables = [&]() {
        tabs = true;
        const int nb = ((jobA >= 0) + (jobB >= 0)) * (PCAP * 8);
        if (nb == 0) return;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(su32(pready)), "r"(nb) : "memory");
        if (jobA >= 0)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                       ::"r"(su32(psA)), "l"(ptab + (size_t)jobA * pstride), "r"(PCAP * 8), "r"(su32(pready)) : "memory");
        if (jobB >= 0)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                       ::"r"(su32(psB)), "l"(ptab + (size_t)jobB * pstride), "r"(PCAP * 8), "r"(su32(pready)) : "memory");
      };
      int nclA = 0, nclB = 0;
      auto slotwait = [&](int u) {
        if (u >= NS) mwait(empty + u % NS, (uint32_t)((u / NS - 1) & 1));
      };
      auto put = [&](unsigned long long a) {
        slotwait(i);
        issue<NS, L2H>(sm, full, i % NS, a);
        if (ST == 1 && i < ULOGC) ulog[blockIdx.x * ULOGC + i] = a;
        ++i;
        if (!tabs) issue_tables();
      };
      // one phase: static units [k0, k1) of the row, then pool claims (job >= 0)
      auto phase = [&](int k0, int k1, int job, const unsigned long long* ps, int& ncl, int stampPool, int stampStatic, int stampClaim) {
        int c = 0;
        bool early = false;                                         // the claim in c was issued before the last static slot wait
        unsigned long long tiss = 0, tret = 0;
        const bool pooled = job >= 0;
        for (int k = k0; k < k1; ++k) {
          if (pooled && k == k1 - 1) {                              // first claim in flight before the last static slot wait
            if (ST) tiss = gtm();
            c = atomicAdd(ctr + job, 1);
            early = true;
          }
          unsigned long long a;
          if (k < NS) {
            a = row[1 + k];
#pragma unroll
            for (int s = 0; s < NS; ++s) if (k == s) a = pre[s];
          } else {
            a = row[1 + k];
          }
          put(a);
        }
        if (ST) stp[blockIdx.x * 32 + stampStatic] = gt();
        if (pooled) {
          if (!pw) {                                                   // pool tables are in smem (done long ago)
            if (!tabs) issue_tables();
            mwait(pready, 0u);
            pw = true;
          }
          if (k1 == k0) {
            if (ST) tiss = gtm();
            c = atomicAdd(ctr + job, 1);
          }
          const int size = (int)ps[0], nc = (int)ps[1];
          while (true) {
            if (c >= size) {
              if (ST) {                                            // round trip of the failing (last) claim: issue / result
                tret = gtm();
                stp[blockIdx.x * 32 + stampClaim] = tiss;
                stp[blockIdx.x * 32 + stampClaim + 1] = tret;
                stp[blockIdx.x * 32 + (stampClaim == 15 ? 25 : 26)] = early ? 1ull : 0ull;
              }
              if (c == size + nc - 1) ctr[job] = 0;                // last participant: self-reset
              break;
            }
            const unsigned long long a = ps[2 + c];
            slotwait(i);
            issue<NS, L2H>(sm, full, i % NS, a);
            if (ST == 1 && i < ULOGC) ulog[blockIdx.x * ULOGC + i] = a;
            ++i; ++ncl;
            if (ST) tiss = gtm();
            c = atomicAdd(ctr + job, 1);                            // next claim in flight during this unit's TMA
            early = false;
          }
        }
        if (ST) stp[blockIdx.x * 32 + stampPool] = gt();
      };
      phase(0, nAs, jobA, psA, nclA, 11, 10, 15);
      vtot[1] = i;                                                  // dynamic A end
      phase(nAs, n, jobB, psB, nclB, 14, 12, 17);
      vtot[0] = i;
      slotwait(i);
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(su32(full + i % NS)) : "memory");  // sentinel
      if (ST) {
        stp[blockIdx.x * 32 + 21] = (unsigned long long)nclA;
        stp[blockIdx.x * 32 + 22] = (unsigned long long)nclB;
        stp[blockIdx.x * 32 + 23] = (unsigned long long)i;
        stp[blockIdx.x * 32 + 24] = (unsigned long long)vtot[1];
      }
    }
  } else {
    const int ct = tid - 32;
    for (int i = 0;; ++i) {
      const int s = i % NS;
      mwait(full + s, (uint32_t)((i / NS) & 1));
      const int tot = vtot[0];                                      // the end-of-stream test rides on the data load's latency:
      uint32_t v0, v1, v2, v3;                                      // both loads and the stamp are issued before the branch
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                   : "r"(su32(sm + s * UNIT + (ct + 128 * (i % 18)) * 16)) : "memory");
      if (ST && tid == 32 && i < TLCAP) tl[i] = gt();               // (the sentinel iteration writes tl[tot], never read)
      if (i >= tot) break;                                          // sentinel: this slot's data is not a unit
      acc.x ^= v0; acc.y ^= v1; acc.z ^= v2; acc.w ^= v3;
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(su32(empty + s)) : "memory");
    }
  }
  for (int o = 16; o; o >>= 1) {
    acc.x ^= __shfl_xor_sync(0xffffffffu, acc.x, o); acc.y ^= __shfl_xor_sync(0xffffffffu, acc.y, o);
    acc.z ^= __shfl_xor_sync(0xffffffffu, acc.z, o); acc.w ^= __shfl_xor_sync(0xffffffffu, acc.w, o);
  }
  __shared__ uint4 red[NTH / 32];
  if (lane == 0) red[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    uint4 r = red[0];
    for (int w = 1; w < NTH / 32; ++w) { r.x ^= red[w].x; r.y ^= red[w].y; r.z ^= red[w].z; r.w ^= red[w].w; }
    sink[blockIdx.x] = r;
    if (ST) {
      stp[blockIdx.x * 32 + 5] = gt();   // exit first; the landing stamps below are written after it
      const int tot = vtot[0], ae = vtot[1];
      if (tot > 0 && tot <= TLCAP) { stp[blockIdx.x * 32 + 8] = tl[0]; stp[blockIdx.x * 32 + 13] = tl[tot - 1]; }
      if (ae > 0 && ae <= TLCAP) stp[blockIdx.x * 32 + 9] = tl[ae - 1];
    }
    ctr[CNT0 + blockIdx.x] = vtot[0];   // units this CTA issued / consumed, ALL ST modes (one 4 B store like the sink's): the host sums it per replay
  }
}
}  // namespace fps

template <int NS, int L2H, int ST>
static void launch(torch::Tensor tab, int64_t stride, torch::Tensor sink, torch::Tensor stp, torch::Tensor ulog,
                   torch::Tensor ptab, int64_t pstride, torch::Tensor ctr, int64_t grid) {
  const size_t smem = (size_t)NS * fps::UNIT + 2 * NS * 8 + 16 + (size_t)2 * fps::PCAP * 8 + (size_t)fps::TLCAP * 8 + 16;
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(fps::v3p_stream<NS, L2H, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess, "smem attr");
    attr = true;
  }
  fps::v3p_stream<NS, L2H, ST><<<(unsigned)grid, fps::NTH, smem, at::cuda::getCurrentCUDAStream()>>>(
      (const unsigned long long*)tab.data_ptr(), (int)stride, (uint4*)sink.data_ptr(),
      (unsigned long long*)stp.data_ptr(), (unsigned long long*)ulog.data_ptr(),
      (const unsigned long long*)ptab.data_ptr(), (int)pstride, (int*)ctr.data_ptr());
}

void v3p_run(torch::Tensor tab, int64_t stride, torch::Tensor sink, torch::Tensor stp, torch::Tensor ulog,
             torch::Tensor ptab, int64_t pstride, torch::Tensor ctr, int64_t grid, int64_t ns, int64_t l2h, int64_t st) {
  TORCH_CHECK(tab.dtype() == torch::kInt64 && tab.is_contiguous() && tab.numel() == grid * stride && stride % 16 == 0
              && stride >= 1 + ns && (((uintptr_t)tab.data_ptr()) & 127) == 0, "args");
  TORCH_CHECK(sink.numel() * sink.element_size() >= grid * 16, "sink");
  TORCH_CHECK(stp.dtype() == torch::kInt64 && stp.numel() >= grid * 32 && ulog.dtype() == torch::kInt64 && ulog.numel() >= grid * fps::ULOGC, "stamps");
  TORCH_CHECK(ptab.dtype() == torch::kInt64 && pstride >= fps::PCAP && ctr.dtype() == torch::kInt32 && ctr.numel() >= fps::CNT0 + grid, "pool args");
#define L3(NS, L, S) if (ns == NS && l2h == L && st == S) { launch<NS, L, S>(tab, stride, sink, stp, ulog, ptab, pstride, ctr, grid); return; }
#define L3S(NS, L) L3(NS, L, 0) L3(NS, L, 1) L3(NS, L, 2)
#if V3P_NS3
  L3S(3, 0) L3S(3, 1)       // sm_90a (the box ring, MAIN_NS = 3): only the ring that runs there is instantiated (6 kernels)
#else
  L3S(1, 0) L3S(1, 1) L3S(2, 0) L3S(2, 1)   // local sm_120 (99 KB smem): NS = 1, and NS = 2 as the ring-wrap selftest
#endif
#undef L3S
#undef L3
  TORCH_CHECK(false, "ns must be 1, 2 or 3, l2h 0 or 1, st 0, 1 or 2");
}
'''
    return prefix + kern


CPP_SRC = ("void v3p_run(torch::Tensor tab, int64_t stride, torch::Tensor sink, torch::Tensor stp, torch::Tensor ulog, "
           "torch::Tensor ptab, int64_t pstride, torch::Tensor ctr, int64_t grid, int64_t ns, "
           "int64_t l2h, int64_t st);")
_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        ns3 = int(major == 9)
        _EXT = load_inline(name=f"okc_v3p_stream6_sm{arch}", cpp_sources=CPP_SRC, cuda_sources=_src(), functions=["v3p_run"],
                           extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo", f"-DV3P_NS3={ns3}"],
                           verbose=False)
    return _EXT


def build_pools(lists, nA, expert_of, mode, E=2):
    """lists: per-CTA unit addresses [A..., B...] (nA[b] A units). mode 'off' | 'job' | 'phase'.
    -> (static lists, meta flat [nAs, jobA, jobB] * G (for pack_table), ptab int64 [NJ * PSTRIDE], stats). Pool unit order inside a pool = CTA order,
    each CTA's pooled units in list order. 'job': job of (phase, CTA) = (phase, expert of the CTA's LAST unit of that phase),
    pooled units go to that pool whatever their own expert (stats['cross_expert'] counts those)."""
    G = len(lists)
    static, meta = [], []
    jobs, pools, ncta, cross = {}, [], [], 0

    def job_id(key):
        if key not in jobs:
            jobs[key] = len(pools)
            pools.append([])
            ncta.append(0)
        return jobs[key]
    jid = []
    for b in range(G):
        la, lb = lists[b][:nA[b]], lists[b][nA[b]:]
        st_a, st_b, js = la, lb, []
        for p, ph in enumerate((la, lb)):
            if mode == "off" or (mode == "job" and not ph):
                js.append(-1)
                continue
            key = (p, expert_of(ph[-1]) if mode == "job" else -1)
            j = job_id(key)
            e = min(E, len(ph))
            cut = ph[len(ph) - e:]
            for a in cut:
                if mode == "job" and expert_of(a) != key[1]:
                    cross += 1
            pools[j] += cut
            ncta[j] += 1
            js.append(j)
            if p == 0:
                st_a = ph[:len(ph) - e]
            else:
                st_b = ph[:len(ph) - e]
        static.append(st_a + st_b)
        meta += [len(st_a), js[0], js[1]]
    nj = max(len(pools), 1)
    flat = [0] * (nj * PSTRIDE)
    for j, pl in enumerate(pools):
        assert 2 + len(pl) <= PSTRIDE, f"pool {j} too big ({len(pl)})"
        flat[j * PSTRIDE: j * PSTRIDE + 2 + len(pl)] = [len(pl), ncta[j]] + pl
    stats = {"jobs": len(pools), "pooled_units": sum(map(len, pools)), "cross_expert": cross,
             "pool_size_max": max(map(len, pools)) if pools else 0, "participants_max": max(ncta) if ncta else 0,
             "participants_min_med_max": [min(ncta), sorted(ncta)[len(ncta) // 2], max(ncta)] if ncta else None,
             "ctas_in_pools_with_2plus_participants": sum(n_ for n_ in ncta if n_ > 1)}
    return static, meta, flat, stats


def pack_table(static, meta, dev):
    """fp_stream.table() of the static lists with the row header packed into row[0]:
    n | nAs << 16 | (jobA + 1) << 32 | (jobB + 1) << 48 (the kernel reads it with the first NS addresses, one 128 B line)"""
    flat, stride = fp_stream.table(static, None)
    for b, l in enumerate(static):
        nas, ja, jb = meta[3 * b: 3 * b + 3]
        assert len(l) < 65536 and nas < 65536 and flat[b * stride] == len(l)
        flat[b * stride] = len(l) | (nas << 16) | ((ja + 1) << 32) | ((jb + 1) << 48)
    return torch.tensor(flat, dtype=torch.int64, device=dev), stride
