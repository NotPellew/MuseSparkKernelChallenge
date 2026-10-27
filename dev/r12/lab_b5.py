"""B5: router hi/lo at 24 bits, same lsk geometry as the plain route.

The codec is codec_b5.py. This kernel is the lsk HILO kernel with the weight
load replaced: 3 byte planes, the 24-bit decode, then the cap-8 escape patch,
then the same mma and the same cluster reduction. WK stays 8 and S stays 8,
so a bit-exact match against lsk_launch is the numeric test. m=128 and m=256
have no kernel (LSK_MAX_ROWS).

Local check:
  OKC_MEM=10G dev/gpurun bash -c 'CUDA_HOME=/usr/local/cuda-13.4 .venv-judge/bin/python dev/r12/lab_b5.py --check'
"""
import hashlib
import importlib.util
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
if not os.environ.get("CUDA_HOME") and os.path.isdir("/usr/local/cuda-13.4"):
    os.environ["CUDA_HOME"] = "/usr/local/cuda-13.4"

import torch

import codec_b5
import reference

path = os.path.join(HERE, "cand_r12_a.py")
spec = importlib.util.spec_from_file_location("cand_r12_a_b5", path)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

# var -> (NB, RBW, D, MINB). WK is 8, the router kernel's K split. HILO output.
VARS = {10: (1, 1, 2, 2), 12: (2, 1, 2, 2), 13: (4, 1, 1, 2)}
# (name, m, var, S, evict). m=9 is the bucket-16 edge. m=128/256 are not launched.
JOBS = [
    ("r1", 1, 10, 8, 0),
    ("r8", 8, 10, 8, 1),
    ("r9", 9, 12, 8, 1),
    ("r16", 16, 12, 8, 1),
    ("r32", 32, 13, 8, 1),
]

_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint4 ldg_x(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ int ldg_i(const int* p) {
  int v;
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void ldg8(const void* p, uint64_t pol, uint32_t& x, uint32_t& y) {
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
               : "=r"(x), "=r"(y) : "l"(p), "l"(pol));
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t byte_of(uint32_t x, uint32_t y, int e) {
  uint32_t v = e < 4 ? x : y;
  return (v >> ((e & 3) * 8)) & 0xFF;
}
__device__ __forceinline__ void dec24(uint32_t c, uint32_t q, uint32_t& hi, uint32_t& lo) {
  uint32_t b0 = c & 1u;
  uint32_t e_hi = ((((c >> 1) & 7u) + q) << 1) | b0;
  hi = (((c >> 11) & 1u) << 15) | (e_hi << 7) | ((c >> 4) & 0x7Fu);
  uint32_t j = (c >> 13) & 0xFu;
  uint32_t e_lo = e_hi - 8u - j;
  lo = (((c >> 12) & 1u) << 15) | (e_lo << 7) | ((c >> 17) & 0x7Fu);
}
__device__ __forceinline__ uint4 pack8(const uint32_t* e) {
  return make_uint4(e[0] | (e[1] << 16), e[2] | (e[3] << 16), e[4] | (e[5] << 16), e[6] | (e[7] << 16));
}

constexpr int WK = 8;

template <int NB, int RBW>
__host__ __device__ int smem_bytes(int S) {
  return (WK + (S > 1 ? S : 0)) * NB * 8 * RBW * 16 * 4;
}

template <int NB, int RBW, int D, int MINB>
__global__ void __launch_bounds__(WK * 32, MINB)
b5_kernel(const uint8_t* __restrict__ wp, const __nv_bfloat16* __restrict__ x, float* __restrict__ out,
          const int* __restrict__ rec, const int* __restrict__ rcnt, int M, int N, int K, int S, int evict,
          uint32_t q) {
  constexpr int MT = NB * 8;
  constexpr int BN = RBW * 16;
  constexpr int E = MT * BN;
  extern __shared__ float smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  int rank = 0;
  if (S > 1) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const int tile = blockIdx.x / S;
  const int m0 = blockIdx.y * MT;
  const int NCH = K >> 6;
  const int c_lo = (rank * NCH) / S, c_hi = ((rank + 1) * NCH) / S;
  const int nj = c_hi - c_lo > warp ? (c_hi - c_lo - warp + WK - 1) / WK : 0;
  uint64_t pol;
  if (evict) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));

  const uint4* xr[NB];
  bool xv[NB];
#pragma unroll
  for (int j = 0; j < NB; ++j) {
    const int row = m0 + 8 * j + g;
    xv[j] = row < M;
    xr[j] = reinterpret_cast<const uint4*>(x + (size_t)(xv[j] ? row : 0) * K + 16 * t);
  }
  float acc[RBW][NB][4];
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;

  uint4 wa[D][RBW][8];
  uint4 xb[D][NB][2];
  auto load = [&](int d, int c) {
#pragma unroll
    for (int r = 0; r < RBW; ++r) {
      const int rb = tile * RBW + r;
      const int grp = rb * NCH + c;
      const int cnt = ldg_i(rcnt + grp);
      uint32_t rw0[8], rw1[8];
      if (cnt > 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          if (e < cnt) {
            rw0[e] = static_cast<uint32_t>(ldg_i(rec + (grp * 8 + e) * 2));
            rw1[e] = static_cast<uint32_t>(ldg_i(rec + (grp * 8 + e) * 2 + 1));
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t p0x, p0y, p1x, p1y, p2x, p2y;
        const uint8_t* base = wp + (((((size_t)rb * NCH + c) * 4 + i) * 3) * 256) + lane * 8;
        ldg8(base, pol, p0x, p0y);
        ldg8(base + 256, pol, p1x, p1y);
        ldg8(base + 512, pol, p2x, p2y);
        uint32_t hv[8], lv[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          uint32_t code = byte_of(p0x, p0y, e) | (byte_of(p1x, p1y, e) << 8) | (byte_of(p2x, p2y, e) << 16);
          dec24(code, q, hv[e], lv[e]);
          if (cnt > 0) {
#pragma unroll
            for (int z = 0; z < 8; ++z) {
              if (z < cnt) {
                uint32_t key = rw0[z] & 0xFFFFu;
                if (((key >> 8) & 3u) == (uint32_t)i && ((key >> 3) & 31u) == (uint32_t)lane && (key & 7u) == (uint32_t)e) {
                  hv[e] = rw0[z] >> 16;
                  lv[e] = rw1[z] & 0xFFFFu;
                }
              }
            }
          }
        }
        wa[d][r][i * 2] = pack8(hv);
        wa[d][r][i * 2 + 1] = pack8(lv);
      }
    }
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      if (xv[j]) {
        xb[d][j][0] = ldg_x(xr[j] + c * 8);
        xb[d][j][1] = ldg_x(xr[j] + c * 8 + 1);
      } else {
        xb[d][j][0] = make_uint4(0, 0, 0, 0);
        xb[d][j][1] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto compute = [&](int d) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        const uint4& xx = xb[d][j][i >> 1];
        const uint32_t b0 = (i & 1) ? xx.z : xx.x, b1 = (i & 1) ? xx.w : xx.y;
#pragma unroll
        for (int r = 0; r < RBW; ++r) {
          const uint4& a0 = wa[d][r][i * 2];
          const uint4& a1 = wa[d][r][i * 2 + 1];
          mma16816(acc[r][j], a0.x, a0.y, a0.z, a0.w, b0, b1);
          mma16816(acc[r][j], a1.x, a1.y, a1.z, a1.w, b0, b1);
        }
      }
    }
  };
  const int c0 = c_lo + warp;
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) load(d, c0 + d * WK);
  for (int j0 = 0; j0 < nj; j0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      if (j0 + d < nj) {
        compute(d);
        if (j0 + d + D < nj) load(d, c0 + (j0 + d + D) * WK);
      }
    }
  }

  float* red = smem;
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const int na = r * 16 + g, tk = j * 8 + 2 * t;
      float* p = red + (warp * MT + tk) * BN + na;
      p[0] = acc[r][j][0];
      p[BN] = acc[r][j][1];
      p[8] = acc[r][j][2];
      p[BN + 8] = acc[r][j][3];
    }
  float* rbuf = smem + WK * E;
  __syncthreads();
  const size_t obase = (size_t)m0 * N + (size_t)tile * BN;
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  for (int qq = threadIdx.x; qq < E; qq += WK * 32) {
    float v = red[qq];
#pragma unroll
    for (int w = 1; w < WK; ++w) v += red[w * E + qq];
    const int tok = qq / BN, nl = qq - tok * BN;
    if (S == 1) {
      if (m0 + tok < M) out[obase + (size_t)tok * N + nl] = v;
    } else {
      uint32_t loc = (uint32_t)__cvta_generic_to_shared(rbuf + rank * E + qq), rem;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(loc), "r"(0));
      asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rem), "f"(v) : "memory");
    }
  }
  if (S > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (rank == 0) {
      for (int qq = threadIdx.x; qq < E; qq += WK * 32) {
        float v = rbuf[qq];
        for (int s = 1; s < S; ++s) v += rbuf[s * E + qq];
        const int tok = qq / BN, nl = qq - tok * BN;
        if (m0 + tok < M) out[obase + (size_t)tok * N + nl] = v;
      }
    }
  }
}

template <int NB, int RBW, int D, int MINB>
int launch(const void* wp, const void* x, void* out, const void* rec, const void* rcnt, int M, int N, int K,
           int S, int evict, uint32_t q, cudaStream_t stream) {
  int smem = smem_bytes<NB, RBW>(S);
  auto kern = b5_kernel<NB, RBW, D, MINB>;
  static int smem_set = 48 * 1024;
  cudaError_t e;
  if (smem > smem_set) {
    e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) { cudaGetLastError(); return (int)e; }
    smem_set = smem;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3((unsigned)(N / (RBW * 16) * S), (unsigned)((M + NB * 8 - 1) / (NB * 8)), 1);
  cfg.blockDim = dim3(WK * 32, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = S > 1 ? 1 : 0;
  e = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wp, (const __nv_bfloat16*)x, (float*)out,
                         (const int*)rec, (const int*)rcnt, M, N, K, S, evict, q);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

int64_t b5_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t rec, int64_t rcnt, int64_t M, int64_t N,
                  int64_t K, int64_t S, int64_t evict, int64_t q, int64_t stream) {
#define X(VID, NB_, RBW_, D_, MB_) \
  if (var == VID) return launch<NB_, RBW_, D_, MB_>((const void*)wp, (const void*)x, (void*)out, (const void*)rec, \
      (const void*)rcnt, (int)M, (int)N, (int)K, (int)S, (int)evict, (uint32_t)q, (cudaStream_t)stream);
  X(10, 1, 1, 2, 2)
  X(12, 2, 1, 2, 2)
  X(13, 4, 1, 1, 2)
#undef X
  return -1000;
}
"""

_CPP = """
int64_t b5_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t rec, int64_t rcnt, int64_t M, int64_t N,
                  int64_t K, int64_t S, int64_t evict, int64_t q, int64_t stream);
"""


def build():
    from torch.utils.cpp_extension import load_inline

    cc = torch.cuda.get_device_capability()
    arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
    tag = hashlib.sha1(_SRC.encode()).hexdigest()[:10]
    bdir = os.path.join(tempfile.gettempdir(), f"okc_b5_{arch}_{tag}")
    os.makedirs(bdir, exist_ok=True)
    mod = load_inline(
        f"okc_b5_{tag}", _CPP, cuda_sources=_SRC, functions=["b5_launch"],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
        build_directory=bdir, with_cuda=True, verbose=False,
    )
    print(f"LABB5 built sm_{arch} dir={bdir}", flush=True)
    return mod


def _launch(mod, var, x, blob, n, s, evict):
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    err = mod.b5_launch(
        var, blob["planes"].data_ptr(), x.data_ptr(), out.data_ptr(), blob["rec"].data_ptr(),
        blob["count"].data_ptr(), m, n, k, s, evict, blob["q"], torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError(f"b5_launch var={var} cuda {err}")
    return out


def _ref_lsk(var, x, w, n, s, evict):
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    wp = base._lsk_pack_hilo(hi, lo)
    return base._lsk_run((var, s, evict, 0), x, wp, n, True)


def main():
    if "--dump" in sys.argv:
        out = os.path.join(tempfile.gettempdir(), "b5_router.cu")
        open(out, "w", encoding="utf-8").write(_SRC)
        print(f"dumped {len(_SRC)} bytes {out}")
        return
    props = torch.cuda.get_device_properties(0)
    print(f"LABB5 device {props.name} sms={props.multi_processor_count}", flush=True)
    if base._lsk_build() is None:
        raise SystemExit(f"lsk build failed {base._LSK_ERR}")
    weights = reference.generate_weights(5151)
    w = weights["router"]
    blob = codec_b5.encode_router24(w)
    if blob is None:
        raise SystemExit("encode returned None")
    print(f"LABB5 pack q={blob['q']} exc={blob['nexc']} maxchunk={int(blob['count'].max())} "
          f"bytes={blob['planes'].numel()}", flush=True)
    # The plain hi/lo pair, reconstructed from the codec, must be the original bits.
    hi_b = w.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    lo_b = (w - w.to(torch.bfloat16).float()).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    dh, dl = codec_b5.decode_router24(blob)
    if not torch.equal(dh, hi_b) or not torch.equal(dl, lo_b):
        raise SystemExit("codec round trip failed on the GPU sample")
    print("LABB5 codec bit-exact", flush=True)
    mod = build()
    failed = []
    for name, m, var, s, ev in JOBS:
        nb, _rbw, _d, _mb = VARS[var]
        n = reference.out_features("router", m)
        k = w.shape[1]
        if m > base.LSK_MAX_ROWS * nb * 8:
            print(f"LABB5 {name} SKIP m>{base.LSK_MAX_ROWS * nb * 8}", flush=True)
            failed.append(name)
            continue
        gen = torch.Generator(device=w.device).manual_seed(7000 + m)
        x = base._synthetic_x(m, k, gen, w.device)
        try:
            y = _launch(mod, var, x, blob, n, s, ev)
            ref = _ref_lsk(var, x, w[:n], n, s, ev)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            print(f"LABB5 {name} FAIL {type(e).__name__}: {str(e)[:200]}", flush=True)
            failed.append(name)
            continue
        if torch.equal(y, ref):
            print(f"LABB5 {name} bit-exact vs lsk var={var} S={s}", flush=True)
        else:
            d = (y - ref).abs()
            print(f"LABB5 {name} DIFF max={float(d.max()):.3e} n={(y != ref).sum().item()}", flush=True)
            failed.append(name)
    print(f"DECISION B5 {'FAIL ' + ' '.join(failed) if failed else 'numerics-ok'}", flush=True)
    print("LABB5 GREEN" if not failed else "LABB5 RED", flush=True)


if __name__ == "__main__":
    main()
