
// gluefold K8 finisher. Last-arriving consumer CTA writes K9; every other CTA exits.
// Job 0535's +50 us/token was tid 0's serial __ldcg over every CTA slot, once per token.
// This body has no spin. Slots are S[t*256+c] (coalesced across lanes), summed in a
// fixed warp order, not with fp32 atomics. The last CTA resets the arrival counter.
// No __syncthreads: producer and escape warps have already returned. named_bar(1, NC)
// is the consumer barrier. T<=8 tail: f is zero past N. Both reductions divide by 8192.
__device__ float* d_gf_s1 = nullptr;
__device__ float* d_gf_s2 = nullptr;
__device__ __nv_bfloat16* d_gf_hid = nullptr;
__device__ const __nv_bfloat16* d_gf_gpost = nullptr;
__device__ const __nv_bfloat16* d_gf_gnext = nullptr;
__device__ const __nv_bfloat16* d_gf_gate = nullptr;
__device__ float* d_gf_slots = nullptr;
__device__ int* d_gf_ctr = nullptr;

void sk2_set_gf(at::Tensor s1, at::Tensor s2, at::Tensor hid, at::Tensor gpost, at::Tensor gnext,
                at::Tensor gate, at::Tensor slots, at::Tensor ctr) {
  float* p1 = s1.data_ptr<float>();
  float* p2 = s2.data_ptr<float>();
  __nv_bfloat16* ph = reinterpret_cast<__nv_bfloat16*>(hid.data_ptr());
  const __nv_bfloat16* pgp = reinterpret_cast<const __nv_bfloat16*>(gpost.data_ptr());
  const __nv_bfloat16* pgn = reinterpret_cast<const __nv_bfloat16*>(gnext.data_ptr());
  const __nv_bfloat16* pga = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr());
  float* psl = slots.data_ptr<float>();
  int* pc = ctr.data_ptr<int>();
  C10_CUDA_CHECK(cudaMemcpyToSymbol(d_gf_s1, &p1, sizeof(p1)));
  C10_CUDA_CHECK(cudaMemcpyToSymbol(d_gf_s2, &p2, sizeof(p2)));
  C10_CUDA_CHECK(cudaMemcpyToSymbol(d_gf_hid, &ph, sizeof(ph)));
  C10_CUDA_CHECK(cudaMemcpyToSymbol(d_gf_gpost, &pgp, sizeof(pgp)));
  C10_CUDA_CHECK(cudaMemcpyToSymbol(d_gf_gnext, &pgn, sizeof(pgn)));
  C10_CUDA_CHECK(cudaMemcpyToSymbol(d_gf_gate, &pga, sizeof(pga)));
  C10_CUDA_CHECK(cudaMemcpyToSymbol(d_gf_slots, &psl, sizeof(psl)));
  C10_CUDA_CHECK(cudaMemcpyToSymbol(d_gf_ctr, &pc, sizeof(pc)));
}

__device__ __forceinline__ void gf_ab(float g, float& alpha, float& beta) {
  const float w = g / 0.3f;
  beta = 1.f / (1.f + expf(-w));
  const float signeg = 1.f / (1.f + expf(w));
  alpha = sqrtf(fmaxf(signeg * (1.f + beta), 1e-3f));
}

__device__ __forceinline__ float4 gf_ld4(const float* p) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}

__device__ __forceinline__ void gf_st4(float* p, float x, float y, float z, float w) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(x), "f"(y), "f"(z), "f"(w));
}

__device__ __forceinline__ float4 gf_ldbf4(const __nv_bfloat16* p) {
  unsigned a, b;
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(a), "=r"(b) : "l"(p));
  __nv_bfloat162 u, v;
  u = *reinterpret_cast<__nv_bfloat162*>(&a);
  v = *reinterpret_cast<__nv_bfloat162*>(&b);
  return make_float4(__bfloat162float(u.x), __bfloat162float(u.y), __bfloat162float(v.x), __bfloat162float(v.y));
}

__device__ __forceinline__ void gf_stbf4(__nv_bfloat16* p, float x, float y, float z, float w) {
  __nv_bfloat162 u = __floats2bfloat162_rn(x, y);
  __nv_bfloat162 v = __floats2bfloat162_rn(z, w);
  unsigned a = *reinterpret_cast<unsigned*>(&u);
  unsigned b = *reinterpret_cast<unsigned*>(&v);
  asm volatile("st.global.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(a), "r"(b));
}

template <int R, int NC>
__device__ __noinline__ void gf_k8_epilogue(const __nv_bfloat16* __restrict__ out, int M, int N, int K,
                                           int cta, int tid) {
  static_assert(NC == 128 || NC == 256, "gff finisher: unpooler consumer width");
  static_assert(8192 % NC == 0, "gff finisher: hidden covers an integer column count");
  static_assert((NC >> 5) <= 8, "gff finisher: smem warp slots");
  __shared__ int is_last;
  __shared__ float wsum[8][32];
  __shared__ float smred[8];
  if (K != 4096 || M <= 0 || M > 32 || d_gf_s1 == nullptr) return;

  float part[32];
#pragma unroll
  for (int t = 0; t < 32; ++t) part[t] = 0.f;
  for (int t = 0; t < M; ++t) {
    float p = 0.f;
    for (int r = tid; r < R; r += NC) {
      const int col = cta * R + r;
      const float fv = __bfloat162float(out[(size_t)t * (size_t)N + col]);
      const float gp = 1.f + __bfloat162float(d_gf_gpost[col]);
      const float fh = fv * gp;
      p += fh * fh;
    }
    part[t] = p;
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;
  for (int t = 0; t < M; ++t) {
    float v = part[t];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) wsum[warp][t] = v;
  }
  named_bar(1, NC);
  if (tid == 0) {
    const int nwarps_w = NC >> 5;
    for (int t = 0; t < M; ++t) {
      float s = 0.f;
      for (int w = 0; w < nwarps_w; ++w) s += wsum[w][t];
      d_gf_slots[t * 256 + cta] = s;
    }
    __threadfence();
    int ticket;
    asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(ticket) : "l"(d_gf_ctr) : "memory");
    is_last = (ticket == (int)gridDim.x - 1);
  }
  named_bar(1, NC);
  if (!is_last) return;

  // The winning thread's acq_rel is thread-scoped. Every consumer thread acquires the
  // counter so the slot loads below see every other CTA's stores.
  int seen;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(seen) : "l"(d_gf_ctr) : "memory");
  asm volatile("" :: "r"(seen) : "memory");

  const int nwarps = NC >> 5;
  const int ncta = (int)gridDim.x;
  // One warp per token. 32 lanes, 4 or 8 coalesced __ldcg, fixed xor order.
  for (int base = 0; base < M; base += nwarps) {
    const int token = base + warp;
    if (token < M) {
      float acc = 0.f;
#pragma unroll 1
      for (int c = lane; c < ncta; c += 32)
        acc += __ldcg(d_gf_slots + token * 256 + c);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
      if (lane == 0) wsum[0][token] = acc;
    }
  }
  named_bar(1, NC);

  // T=1 (M < nwarps, M divides): every warp works that one token. Otherwise one warp
  // per token and the warp walks its tokens. Columns are float4, one owner each.
  const int warps_per = (M <= nwarps && (nwarps % M) == 0) ? (nwarps / M) : 1;
  const int group = nwarps / warps_per;
  const int sub = warp % warps_per;
  const int threads_tok = warps_per << 5;
  const int vec0 = sub * 32 + lane;

  if (warps_per == 1) {
    for (int round = 0; round < M; round += group) {
      const int token = round + warp;
      if (token < M) {
        const float gamma = rsqrtf(wsum[0][token] / 8192.f + 1e-8f);
        float ss = 0.f;
#pragma unroll 1
        for (int v = vec0; v < 2048; v += threads_tok) {
          const int col = v << 2;
          const bool in = col < N;
          const float4 s1v = gf_ld4(d_gf_s1 + (size_t)token * 8192 + col);
          const float4 g4 = gf_ldbf4(d_gf_gate + col);
          float4 f4 = make_float4(0.f, 0.f, 0.f, 0.f);
          float4 p4 = make_float4(0.f, 0.f, 0.f, 0.f);
          if (in) {
            f4 = gf_ldbf4(out + (size_t)token * (size_t)N + col);
            p4 = gf_ldbf4(d_gf_gpost + col);
          }
          float a, b, nrm;
          float4 s2v;
          gf_ab(g4.x, a, b); nrm = in ? f4.x * (1.f + p4.x) * gamma : 0.f; s2v.x = a * s1v.x + b * nrm; ss += s2v.x * s2v.x;
          gf_ab(g4.y, a, b); nrm = in ? f4.y * (1.f + p4.y) * gamma : 0.f; s2v.y = a * s1v.y + b * nrm; ss += s2v.y * s2v.y;
          gf_ab(g4.z, a, b); nrm = in ? f4.z * (1.f + p4.z) * gamma : 0.f; s2v.z = a * s1v.z + b * nrm; ss += s2v.z * s2v.z;
          gf_ab(g4.w, a, b); nrm = in ? f4.w * (1.f + p4.w) * gamma : 0.f; s2v.w = a * s1v.w + b * nrm; ss += s2v.w * s2v.w;
          gf_st4(d_gf_s2 + (size_t)token * 8192 + col, s2v.x, s2v.y, s2v.z, s2v.w);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          ss += __shfl_down_sync(0xffffffffu, ss, off);
        ss = __shfl_sync(0xffffffffu, ss, 0);
        const float scale = rsqrtf(ss / 8192.f + 1e-5f);
#pragma unroll 1
        for (int v = vec0; v < 2048; v += threads_tok) {
          const int col = v << 2;
          const float4 s2v = gf_ld4(d_gf_s2 + (size_t)token * 8192 + col);
          const float4 n4 = gf_ldbf4(d_gf_gnext + col);
          gf_stbf4(d_gf_hid + (size_t)token * 8192 + col,
                   s2v.x * scale * (1.f + n4.x), s2v.y * scale * (1.f + n4.y),
                   s2v.z * scale * (1.f + n4.z), s2v.w * scale * (1.f + n4.w));
        }
      }
    }
  } else {
    for (int round = 0; round < M; round += group) {
      const int token = round + (warp / warps_per);
      const bool active = token < M;
      float ss = 0.f;
      float gamma = 0.f;
      if (active) gamma = rsqrtf(wsum[0][token] / 8192.f + 1e-8f);
      if (active) {
#pragma unroll 1
        for (int v = vec0; v < 2048; v += threads_tok) {
          const int col = v << 2;
          const bool in = col < N;
          const float4 s1v = gf_ld4(d_gf_s1 + (size_t)token * 8192 + col);
          const float4 g4 = gf_ldbf4(d_gf_gate + col);
          float4 f4 = make_float4(0.f, 0.f, 0.f, 0.f);
          float4 p4 = make_float4(0.f, 0.f, 0.f, 0.f);
          if (in) {
            f4 = gf_ldbf4(out + (size_t)token * (size_t)N + col);
            p4 = gf_ldbf4(d_gf_gpost + col);
          }
          float a, b, nrm;
          float4 s2v;
          gf_ab(g4.x, a, b); nrm = in ? f4.x * (1.f + p4.x) * gamma : 0.f; s2v.x = a * s1v.x + b * nrm; ss += s2v.x * s2v.x;
          gf_ab(g4.y, a, b); nrm = in ? f4.y * (1.f + p4.y) * gamma : 0.f; s2v.y = a * s1v.y + b * nrm; ss += s2v.y * s2v.y;
          gf_ab(g4.z, a, b); nrm = in ? f4.z * (1.f + p4.z) * gamma : 0.f; s2v.z = a * s1v.z + b * nrm; ss += s2v.z * s2v.z;
          gf_ab(g4.w, a, b); nrm = in ? f4.w * (1.f + p4.w) * gamma : 0.f; s2v.w = a * s1v.w + b * nrm; ss += s2v.w * s2v.w;
          gf_st4(d_gf_s2 + (size_t)token * 8192 + col, s2v.x, s2v.y, s2v.z, s2v.w);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          ss += __shfl_down_sync(0xffffffffu, ss, off);
        if (lane == 0) smred[warp] = ss;
      } else if (lane == 0) {
        smred[warp] = 0.f;
      }
      named_bar(1, NC);
      if (lane == 0 && sub == 0 && active) {
        float tot = 0.f;
        for (int w = 0; w < warps_per; ++w) tot += smred[warp + w];
        wsum[1][token] = tot;
      }
      named_bar(1, NC);
      if (active) {
        const float scale = rsqrtf(wsum[1][token] / 8192.f + 1e-5f);
#pragma unroll 1
        for (int v = vec0; v < 2048; v += threads_tok) {
          const int col = v << 2;
          const float4 s2v = gf_ld4(d_gf_s2 + (size_t)token * 8192 + col);
          const float4 n4 = gf_ldbf4(d_gf_gnext + col);
          gf_stbf4(d_gf_hid + (size_t)token * 8192 + col,
                   s2v.x * scale * (1.f + n4.x), s2v.y * scale * (1.f + n4.y),
                   s2v.z * scale * (1.f + n4.z), s2v.w * scale * (1.f + n4.w));
        }
      }
    }
  }
  named_bar(1, NC);
  if (tid == 0) {
    asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(d_gf_ctr), "r"(0) : "memory");
  }
}
