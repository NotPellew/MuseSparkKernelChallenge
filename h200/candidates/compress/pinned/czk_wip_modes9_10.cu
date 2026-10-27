// Lossless-compressed BF16 skinny GEMM (out[M, N] = x[M, K] @ W[N, K]^T), Marlin-style. MEASUREMENT ONLY.
//
// Built to PTX (compute_90) by build_czk.py and loaded with the CUDA driver (cuModuleLoadData), so the judge only
// JITs PTX (no nvcc) and the 5070 Ti runs the very same PTX.
//
// Weights live in "fragment order": tile T = 16 rows, step j = 32 columns; lane L = 4g + t of the warp holds rows
// {16T + g, 16T + g + 8} x columns 32j + 8t + [0, 8) -> 16 weights, as 4 groups w = 2h + r (h = k16 half, r = row
// select) of 4 consecutive columns 32j + 8t + 4h + [0, 4) of row 16T + g + 8r.  The MMA k-slots are permuted
// consistently for W and x (lane t's x registers are x[tok][32j + 8t + 0..7]), so one 16-B load per lane and n8 tile
// feeds both k16 MMAs of the step.
//
// MODE 0: plain bf16 in fragment order: [T][J][32 lanes][16 bf16] (32 B per lane per step).
// MODE 1: compressed, 12 bits/weight, "low-byte" format:
//     s plane [T][J][32][16 B]: byte = exact bf16 low byte (exponent bit 0 | 7 mantissa bits);
//     c plane [T][J][32][8 B]: nibble = sign << 3 | (exponent >> 1) - Q, for exponents in [2Q, 2Q + 16);
//       word 0: lo nibbles = group 0, hi nibbles = group 1; word 1: groups 2 (lo) and 3 (hi).
//     Weights outside the window are stored as code 0 / low byte 0 (decodes to Wa = 2^(2Q - 127)) and patched
//     exactly in the epilogue: acc += x[col] * (-Wa), then acc += x[col] * Wtrue (each product exact in FP32).
//     Decode: 6 integer ops per 4 weights (and/shr, add, shl/-, lop3, prmt, prmt).
// MODE 2: compressed bytes, decode replaced by 2 prmt per 4 weights (wrong values; the decode-ALU-free floor).
//
// Grid (N / (16 RT), S); block 32 * RT * KW. Warp (r = w % RT, kw = w / RT) handles tile blockIdx.x * RT + r over
// its KW-th share of the CTA's K share. Epilogue: per-warp fragments -> smem, sum over KW, exact patch, then either
// store bf16 (S == 1) or FP32 partial + last-arriver reduce (self-resetting counter per row group).
// No headers (NVRTC-friendly): own fixed-width types and bf16 helpers.
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
struct bf16raw { uint16_t v; };
#define __nv_bfloat16 bf16raw
static __device__ __forceinline__ float bf2f(bf16raw b) { return __uint_as_float(((uint32_t)b.v) << 16); }
static __device__ __forceinline__ bf16raw f2bf(float f) {
    uint16_t h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f));
    bf16raw r;
    r.v = h;
    return r;
}

#define ARGS                                                                                                   \
    const uint8_t *__restrict__ wa, const uint8_t *__restrict__ wc, const __nv_bfloat16 *__restrict__ x,       \
        __nv_bfloat16 *__restrict__ out, float *__restrict__ ws, int *__restrict__ cnt,                       \
        const int *__restrict__ seg_off, const uint32_t *__restrict__ exc_rc, const float *__restrict__ exc_v,  \
        int M, int N, int K, int S, int RT, int KW, uint32_t q4, float neg_wa
#define ARGN wa, wc, x, out, ws, cnt, seg_off, exc_rc, exc_v, M, N, K, S, RT, KW, q4, neg_wa

static __device__ __forceinline__ uint4 ld_stream16(const void *p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
static __device__ __forceinline__ uint2 ld_stream8(const void *p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
static __device__ __forceinline__ uint4 ld_stream16h(const void *p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
static __device__ __forceinline__ uint2 ld_stream8h(const void *p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
template <bool H> static __device__ __forceinline__ uint4 ldw16(const void *p) {
    return H ? ld_stream16h(p) : ld_stream16(p);
}
template <bool H> static __device__ __forceinline__ uint2 ldw8(const void *p) {
    return H ? ld_stream8h(p) : ld_stream8(p);
}
static __device__ __forceinline__ uint32_t smem_u32(const void *p) {
    uint32_t a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}
static __device__ __forceinline__ void cp16(uint32_t dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
static __device__ __forceinline__ void cp8(uint32_t dst, const void *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(dst), "l"(src) : "memory");
}
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> static __device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
static __device__ __forceinline__ uint4 ld_x16(const void *p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
static __device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}
static __device__ __forceinline__ void mma16816(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 4 weights: low bytes s, codes in the low (HI=false) or high (HI=true) nibbles of the bytes of c -> 2 bf16x2.
template <int MODE, bool HI>
static __device__ __forceinline__ void dec4(uint32_t s, uint32_t c, uint32_t q4, uint32_t &r0, uint32_t &r1) {
    if (MODE == 2) {
        r0 = prmt(s, c, 0x5140);
        r1 = prmt(s, c, 0x7362);
        return;
    }
    uint32_t rh;
    if (HI) {
        uint32_t rq = ((c >> 4) & 0x07070707u) + q4;
        rh = (c & 0x80808080u) | rq;
    } else {
        uint32_t rq = (c & 0x07070707u) + q4;
        rh = ((c << 4) & 0x80808080u) | rq;
    }
    r0 = prmt(s, rh, 0x5140);
    r1 = prmt(s, rh, 0x7362);
}

#define PP (2 * MT)
template <int MODE, int MT, int U>
static __device__ __forceinline__ void czk_body(ARGS) {
    // MODE 0 plain, 1 compressed, 2 compressed + 2-prmt pseudo decode, 3 = 1 with L2::256B load hint, 4 = 0 + hint,
    // 5 = compressed with a per-warp cp.async smem ring of U stages (compact loop), 6 = plain with the same ring.
    // 7 / 8 = 5 / 6 with two row tiles per warp (RPW = 2: the x fragments feed 2 x the MMAs).
    // 9 / 10 = compressed / plain with a CTA pipeline: per-warp cp.async W ring + a CTA-shared cp.async x ring of the
    // same depth (stage = SPS steps, one __syncthreads per stage), KW must be 1 (all warps share the K range).
    constexpr bool PLAIN = (MODE == 0 || MODE == 4 || MODE == 6 || MODE == 8 || MODE == 10);
    constexpr bool HINT = (MODE == 3 || MODE == 4);
    constexpr bool CTAP = (MODE >= 9);
    constexpr bool CA = (MODE >= 5 && MODE <= 8);
    constexpr int RPW = (MODE == 7 || MODE == 8) ? 2 : 1;
    constexpr int DM = (MODE == 2) ? 2 : 1;
    extern __shared__ float red[];  // [KW][RT * 16][MT * 8 + 1]
    __shared__ int s_last;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int lgRT = __ffs(RT) - 1;  // RT, ROWS powers of two
    const int r = warp & (RT - 1);
    const int kw = warp >> lgRT;
    const int lgROWS = lgRT + 4 + (RPW == 2 ? 1 : 0);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int T = (blockIdx.x * RT + r) * RPW;
    const int J = K >> 5;
    const int js0 = (int)(((unsigned)blockIdx.y * (unsigned)J) / (unsigned)S);
    const int js1 = (int)(((unsigned)(blockIdx.y + 1) * (unsigned)J) / (unsigned)S);
    const int j0 = js0 + (int)((unsigned)((js1 - js0) * kw) / (unsigned)KW);
    const int j1 = js0 + (int)((unsigned)((js1 - js0) * (kw + 1)) / (unsigned)KW);
    const int nj = j1 - j0;

    float acc[RPW][MT][4];
#pragma unroll
    for (int q = 0; q < RPW; ++q)
#pragma unroll
        for (int i = 0; i < MT; ++i) acc[q][i][0] = acc[q][i][1] = acc[q][i][2] = acc[q][i][3] = 0.f;
    const size_t tile_bytes_a = (size_t)J * 32 * (PLAIN ? 32 : 16);  // one row tile of the a / c streams
    const size_t tile_bytes_c = (size_t)J * 32 * 8;

    // weight stream pointers (per lane)
    const size_t tile_steps = (size_t)T * J;
    const uint8_t *pa, *pc;
    if (PLAIN) {
        pa = wa + ((tile_steps + j0) * 32 + lane) * 32;
    } else {
        pa = wa + ((tile_steps + j0) * 32 + lane) * 16;
        pc = wc + ((tile_steps + j0) * 32 + lane) * 8;
    }
    // x pointers (per lane, per n8 tile)
    const __nv_bfloat16 *px[MT];
    bool okx[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int tok = i * 8 + g;
        okx[i] = tok < M;
        px[i] = x + (size_t)(okx[i] ? tok : 0) * K + (size_t)j0 * 32 + t * 8;
    }

    constexpr int UR = (CA || CTAP) ? 1 : U;  // register-prefetch depth (unused for CA / CTAP)
    uint4 b0[UR], b1[UR];
    uint2 cb[UR];
#pragma unroll
    for (int u = 0; u < UR; ++u) {
        if (!CA && !CTAP && u < nj) {
            if (PLAIN) {
                b0[u] = ldw16<HINT>(pa + (size_t)u * 1024);
                b1[u] = ldw16<HINT>(pa + (size_t)u * 1024 + 16);
            } else {
                b0[u] = ldw16<HINT>(pa + (size_t)u * 512);
                cb[u] = ldw8<HINT>(pc + (size_t)u * 256);
            }
        }
    }
    uint4 xv[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) xv[i] = (!CTAP && okx[i] && nj > 0) ? ld_x16(px[i]) : make_uint4(0, 0, 0, 0);

    // exception patch: (exception, token) pairs, PP per thread, loaded now (in the shadow of the first weight
    // loads) and applied after the KW reduction; pairs beyond PP * blockDim are handled by a loop at the end.
    const int nthr = blockDim.x;
    const int MM = M < MT * 8 ? M : MT * 8;
    const int lgMM = MM > 1 ? 32 - __clz(MM - 1) : 0;
    int e0 = 0, npairs = 0;
    float pv_x[PP], pv_w[PP];
    int pv_i[PP];
    if (!PLAIN) {
        const int seg = blockIdx.x * S + blockIdx.y;
        e0 = seg_off[seg];
        npairs = (seg_off[seg + 1] - e0) << lgMM;  // (exception, token) pairs, token slots padded to 2^lgMM
#pragma unroll
        for (int i = 0; i < PP; ++i) {
            const int p = threadIdx.x + i * nthr;
            pv_i[i] = -1;
            pv_x[i] = 0.f;
            pv_w[i] = 0.f;
            if (p < npairs && (p & ((1 << lgMM) - 1)) < MM) {
                const int e = e0 + (p >> lgMM), tok = p & ((1 << lgMM) - 1);
                const uint32_t rc = exc_rc[e];
                pv_w[i] = exc_v[e];
                pv_x[i] = bf2f(x[(size_t)tok * K + (rc & 0xFFFF)]);
                pv_i[i] = (int)(rc >> 16) * (MT * 8 + 1) + tok;
            }
        }
    }

    if constexpr (CA) {
        // per-warp ring: U stages x SB bytes; lane-private 16-B (and 8-B) slots, so no barrier inside the loop
        constexpr int SB1 = PLAIN ? 1024 : 768;  // one row tile
        constexpr int SB = SB1 * RPW;
        unsigned char *ring = (unsigned char *)red + (size_t)warp * U * SB;
        const uint32_t rs = smem_u32(ring);
#pragma unroll
        for (int st = 0; st < U - 1; ++st) {
            if (st < nj) {
#pragma unroll
                for (int q = 0; q < RPW; ++q) {
                    const uint32_t d = rs + st * SB + q * SB1;
                    if (PLAIN) {
                        cp16(d + lane * 16, pa + q * tile_bytes_a + (size_t)st * 1024);
                        cp16(d + 512 + lane * 16, pa + q * tile_bytes_a + (size_t)st * 1024 + 16);
                    } else {
                        cp16(d + lane * 16, pa + q * tile_bytes_a + (size_t)st * 512);
                        cp8(d + 512 + lane * 8, pc + q * tile_bytes_c + (size_t)st * 256);
                    }
                }
            }
            cp_commit();
        }
#pragma unroll 1
        for (int jj = 0; jj < nj; ++jj) {
            {
                const int st = jj + U - 1;
                if (st < nj) {
#pragma unroll
                    for (int q = 0; q < RPW; ++q) {
                        const uint32_t d = rs + (st & (U - 1)) * SB + q * SB1;
                        if (PLAIN) {
                            cp16(d + lane * 16, pa + q * tile_bytes_a + (size_t)st * 1024);
                            cp16(d + 512 + lane * 16, pa + q * tile_bytes_a + (size_t)st * 1024 + 16);
                        } else {
                            cp16(d + lane * 16, pa + q * tile_bytes_a + (size_t)st * 512);
                            cp8(d + 512 + lane * 8, pc + q * tile_bytes_c + (size_t)st * 256);
                        }
                    }
                }
                cp_commit();
            }
            uint4 xc[MT];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                xc[i] = xv[i];
                xv[i] = (okx[i] && jj + 1 < nj) ? ld_x16(px[i] + (size_t)(jj + 1) * 32) : make_uint4(0, 0, 0, 0);
            }
            cp_wait<U - 1>();
#pragma unroll
            for (int q = 0; q < RPW; ++q) {
                const unsigned char *slot = ring + (jj & (U - 1)) * SB + q * SB1;
                const uint4 s = *(const uint4 *)(slot + lane * 16);
                uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
                if (PLAIN) {
                    const uint4 s2 = *(const uint4 *)(slot + 512 + lane * 16);
                    a00 = s.x; a02 = s.y; a01 = s.z; a03 = s.w;
                    a10 = s2.x; a12 = s2.y; a11 = s2.z; a13 = s2.w;
                } else {
                    const uint2 c = *(const uint2 *)(slot + 512 + lane * 8);
                    dec4<1, false>(s.x, c.x, q4, a00, a02);
                    dec4<1, true>(s.y, c.x, q4, a01, a03);
                    dec4<1, false>(s.z, c.y, q4, a10, a12);
                    dec4<1, true>(s.w, c.y, q4, a11, a13);
                }
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    mma16816(acc[q][i], a00, a01, a02, a03, xc[i].x, xc[i].y);
                    mma16816(acc[q][i], a10, a11, a12, a13, xc[i].z, xc[i].w);
                }
            }
        }
        cp_wait<0>();
        __syncthreads();  // the reduction buffer below aliases the rings
    }
    if constexpr (CTAP) {
        constexpr int SPS = 4;                       // steps per stage (128 columns)
        constexpr int SB1 = PLAIN ? 1024 : 768;      // W bytes per step per warp
        constexpr int WST = SPS * SB1;               // W bytes per stage per warp
        const int XROW = SPS * 64 + 16;              // x bytes per token row per stage (+16 B: no bank conflicts)
        const int XST = MM * XROW;                   // x bytes per stage
        unsigned char *wring = (unsigned char *)red + (size_t)warp * U * WST;
        unsigned char *xring = (unsigned char *)red + (size_t)(blockDim.x >> 5) * U * WST;
        const uint32_t wrs = smem_u32(wring), xrs = smem_u32(xring);
        const int nst = (nj + SPS - 1) / SPS;
        const int xchunks = MM * SPS * 4;            // 16-B chunks of x per stage
        auto issue = [&](int st) {
            const int slot = st & (U - 1);
#pragma unroll
            for (int q = 0; q < SPS; ++q) {
                const int jj = st * SPS + q;
                if (jj < nj) {
                    const uint32_t d = wrs + slot * WST + q * SB1;
                    if (PLAIN) {
                        cp16(d + lane * 16, pa + (size_t)jj * 1024);
                        cp16(d + 512 + lane * 16, pa + (size_t)jj * 1024 + 16);
                    } else {
                        cp16(d + lane * 16, pa + (size_t)jj * 512);
                        cp8(d + 512 + lane * 8, pc + (size_t)jj * 256);
                    }
                }
            }
            for (int c = threadIdx.x; c < xchunks; c += nthr) {
                const int row = c / (SPS * 4), c16 = c - row * (SPS * 4);
                const int jj = st * SPS + (c16 >> 2);
                if (jj < nj)
                    cp16(xrs + slot * XST + row * XROW + c16 * 16,
                         x + (size_t)row * K + (size_t)(j0 + st * SPS) * 32 + c16 * 8);
            }
        };
#pragma unroll
        for (int st = 0; st < U - 1; ++st) {
            if (st < nst) issue(st);
            cp_commit();
        }
#pragma unroll 1
        for (int st = 0; st < nst; ++st) {
            cp_wait<U - 2>();
            __syncthreads();  // stage st visible to all warps; everyone is done with stage st - 1's slot
            if (st + U - 1 < nst) issue(st + U - 1);
            cp_commit();
            const int slot = st & (U - 1);
#pragma unroll
            for (int q = 0; q < SPS; ++q) {
                const int jj = st * SPS + q;
                if (jj < nj) {
                    const unsigned char *ws_ = wring + slot * WST + q * SB1;
                    const uint4 s = *(const uint4 *)(ws_ + lane * 16);
                    uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
                    if (PLAIN) {
                        const uint4 s2 = *(const uint4 *)(ws_ + 512 + lane * 16);
                        a00 = s.x; a02 = s.y; a01 = s.z; a03 = s.w;
                        a10 = s2.x; a12 = s2.y; a11 = s2.z; a13 = s2.w;
                    } else {
                        const uint2 c = *(const uint2 *)(ws_ + 512 + lane * 8);
                        dec4<1, false>(s.x, c.x, q4, a00, a02);
                        dec4<1, true>(s.y, c.x, q4, a01, a03);
                        dec4<1, false>(s.z, c.y, q4, a10, a12);
                        dec4<1, true>(s.w, c.y, q4, a11, a13);
                    }
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        const uint4 xc = okx[i] ? *(const uint4 *)(xring + slot * XST + (i * 8 + g) * XROW + q * 64 +
                                                                   t * 16)
                                                : make_uint4(0, 0, 0, 0);
                        mma16816(acc[0][i], a00, a01, a02, a03, xc.x, xc.y);
                        mma16816(acc[0][i], a10, a11, a12, a13, xc.z, xc.w);
                    }
                }
            }
        }
        cp_wait<0>();
        __syncthreads();  // the reduction buffer below aliases the rings
    }
    if constexpr (!CA && !CTAP)
    for (int base = 0; base < nj; base += U) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int jj = base + u;
            if (jj < nj) {
                uint4 s = b0[u];
                uint4 s2;
                uint2 c;
                if (PLAIN) s2 = b1[u]; else c = cb[u];
                if (jj + U < nj) {
                    if (PLAIN) {
                        b0[u] = ldw16<HINT>(pa + (size_t)(jj + U) * 1024);
                        b1[u] = ldw16<HINT>(pa + (size_t)(jj + U) * 1024 + 16);
                    } else {
                        b0[u] = ldw16<HINT>(pa + (size_t)(jj + U) * 512);
                        cb[u] = ldw8<HINT>(pc + (size_t)(jj + U) * 256);
                    }
                }
                uint4 xc[MT];
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    xc[i] = xv[i];
                    xv[i] = (okx[i] && jj + 1 < nj) ? ld_x16(px[i] + (size_t)(jj + 1) * 32) : make_uint4(0, 0, 0, 0);
                }
                uint32_t a00, a01, a02, a03, a10, a11, a12, a13;  // A(h=0), A(h=1)
                if (PLAIN) {
                    a00 = s.x; a02 = s.y; a01 = s.z; a03 = s.w;
                    a10 = s2.x; a12 = s2.y; a11 = s2.z; a13 = s2.w;
                } else {
                    dec4<DM, false>(s.x, c.x, q4, a00, a02);
                    dec4<DM, true>(s.y, c.x, q4, a01, a03);
                    dec4<DM, false>(s.z, c.y, q4, a10, a12);
                    dec4<DM, true>(s.w, c.y, q4, a11, a13);
                }
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    mma16816(acc[0][i], a00, a01, a02, a03, xc[i].x, xc[i].y);
                    mma16816(acc[0][i], a10, a11, a12, a13, xc[i].z, xc[i].w);
                }
            }
        }
    }

    // ---- epilogue
    const int RS = MT * 8 + 1;  // row stride in red (floats)
    const int ROWS = RT * 16 * RPW;
    float *myred = red + (size_t)kw * ROWS * RS;
#pragma unroll
    for (int q = 0; q < RPW; ++q)
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int row = (r * RPW + q) * 16 + g;
        const int tok = i * 8 + 2 * t;
        myred[row * RS + tok] = acc[q][i][0];
        myred[row * RS + tok + 1] = acc[q][i][1];
        myred[(row + 8) * RS + tok] = acc[q][i][2];
        myred[(row + 8) * RS + tok + 1] = acc[q][i][3];
    }
    __syncthreads();
    if (KW > 1) {
        for (int e = threadIdx.x; e < ROWS * MM; e += nthr) {
            const int row = e & (ROWS - 1), tok = e >> lgROWS;
            float v = red[row * RS + tok];
            for (int q = 1; q < KW; ++q) v += red[(size_t)q * ROWS * RS + row * RS + tok];
            red[row * RS + tok] = v;
        }
        __syncthreads();
    }
    if (!PLAIN && npairs > 0) {
#pragma unroll
        for (int i = 0; i < PP; ++i) {
            if (pv_i[i] >= 0) {
                atomicAdd(&red[pv_i[i]], pv_x[i] * neg_wa);
                atomicAdd(&red[pv_i[i]], pv_x[i] * pv_w[i]);
            }
        }
        for (int p = threadIdx.x + PP * nthr; p < npairs; p += nthr) {
            const int e = e0 + (p >> lgMM), tok = p & ((1 << lgMM) - 1);
            if (tok >= MM) continue;
            const uint32_t rc = exc_rc[e];
            const float xv1 = bf2f(x[(size_t)tok * K + (rc & 0xFFFF)]);
            const int idx = (int)(rc >> 16) * RS + tok;
            atomicAdd(&red[idx], xv1 * neg_wa);
            atomicAdd(&red[idx], xv1 * exc_v[e]);
        }
        __syncthreads();
    }
    const int row0 = blockIdx.x * ROWS;
    if (S == 1) {
        for (int e = threadIdx.x; e < ROWS * MM; e += nthr) {
            const int row = e & (ROWS - 1), tok = e >> lgROWS;
            out[(size_t)tok * N + row0 + row] = f2bf(red[row * RS + tok]);
        }
        return;
    }
    float *wsp = ws + (size_t)(blockIdx.x * S + blockIdx.y) * ROWS * MM;
    for (int e = threadIdx.x; e < ROWS * MM; e += nthr) {
        const int row = e & (ROWS - 1), tok = e >> lgROWS;
        __stcg(wsp + e, red[row * RS + tok]);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const int prev = atomicAdd(&cnt[blockIdx.x], 1);
        s_last = (prev == S - 1);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    const float *wsb = ws + (size_t)(blockIdx.x * S) * ROWS * MM;
    for (int e = threadIdx.x; e < ROWS * MM; e += nthr) {
        float v = 0.f;
        for (int q = 0; q < S; ++q) v += __ldcg(wsb + (size_t)q * ROWS * MM + e);
        const int row = e & (ROWS - 1), tok = e >> lgROWS;
        out[(size_t)tok * N + row0 + row] = f2bf(v);
    }
    if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
}

#define INST(MODE, MT, U)                                                                                      \
    extern "C" __global__ void __launch_bounds__(256, 2) czk_m##MODE##_t##MT##_u##U(ARGS) {                        \
        czk_body<MODE, MT, U>(ARGN);                                                                           \
    }

INST(0, 1, 4) INST(0, 2, 4) INST(0, 4, 4) INST(0, 1, 8) INST(0, 2, 8)
INST(1, 1, 4) INST(1, 2, 4) INST(1, 4, 4) INST(1, 1, 8) INST(1, 2, 8)
INST(2, 1, 4) INST(2, 2, 4) INST(2, 4, 4) INST(2, 1, 8) INST(2, 2, 8)
INST(3, 1, 4) INST(3, 2, 4) INST(3, 4, 4) INST(3, 1, 8) INST(3, 2, 8)
INST(4, 1, 4) INST(4, 2, 4) INST(4, 4, 4) INST(4, 1, 8) INST(4, 2, 8)
INST(5, 1, 8) INST(5, 2, 8) INST(5, 4, 8) INST(5, 1, 16) INST(5, 2, 16) INST(5, 4, 16)
INST(6, 1, 8) INST(6, 2, 8) INST(6, 4, 8)
INST(7, 1, 8) INST(7, 2, 8) INST(7, 4, 8)
INST(8, 1, 8) INST(8, 2, 8) INST(8, 4, 8)
INST(9, 1, 4) INST(9, 2, 4) INST(9, 4, 4) INST(9, 1, 8) INST(9, 2, 8) INST(9, 4, 8)
INST(10, 1, 4) INST(10, 2, 4) INST(10, 4, 4) INST(10, 1, 8) INST(10, 2, 8) INST(10, 4, 8)

// Decode-throughput microbenchmark (no MMA, no x): stream the planes in fragment order, decode, xor-reduce.
// MODE -1: xor raw bytes (bytes only); 1: exact decode; 2: 2-prmt floor.  Grid-stride over the whole plane.
template <int MODE, int U>
static __device__ __forceinline__ void dthru_body(const uint8_t *__restrict__ sp, const uint8_t *__restrict__ cp,
                                                  uint32_t *__restrict__ sink, long long nlanes_steps, uint32_t q4) {
    const long long gtid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long nthr = (long long)gridDim.x * blockDim.x;
    uint32_t accx = 0;
    for (long long i0 = gtid; i0 < nlanes_steps; i0 += nthr * U) {
        uint4 sv[U];
        uint2 cv[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const long long i = i0 + (long long)u * nthr;
            if (i < nlanes_steps) {
                sv[u] = ld_stream16(sp + i * 16);
                cv[u] = ld_stream8(cp + i * 8);
            } else {
                sv[u] = make_uint4(0, 0, 0, 0);
                cv[u] = make_uint2(0, 0);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (MODE < 0) {
                accx ^= sv[u].x ^ sv[u].y ^ sv[u].z ^ sv[u].w ^ cv[u].x ^ cv[u].y;
            } else {
                uint32_t a, b, c, d, e, f, gg, h;
                dec4<MODE == 2 ? 2 : 1, false>(sv[u].x, cv[u].x, q4, a, b);
                dec4<MODE == 2 ? 2 : 1, true>(sv[u].y, cv[u].x, q4, c, d);
                dec4<MODE == 2 ? 2 : 1, false>(sv[u].z, cv[u].y, q4, e, f);
                dec4<MODE == 2 ? 2 : 1, true>(sv[u].w, cv[u].y, q4, gg, h);
                accx ^= a ^ b ^ c ^ d ^ e ^ f ^ gg ^ h;
            }
        }
    }
    if (accx == 0x12345678u) sink[gtid & 1023] = accx;  // keep the work alive, (almost) never stores
}
extern "C" __global__ void __launch_bounds__(256) czd_raw(const uint8_t *sp, const uint8_t *cp, uint32_t *sink,
                                                          long long n, uint32_t q4) {
    dthru_body<-1, 4>(sp, cp, sink, n, q4);
}
extern "C" __global__ void __launch_bounds__(256) czd_dec(const uint8_t *sp, const uint8_t *cp, uint32_t *sink,
                                                          long long n, uint32_t q4) {
    dthru_body<1, 4>(sp, cp, sink, n, q4);
}
extern "C" __global__ void __launch_bounds__(256) czd_triv(const uint8_t *sp, const uint8_t *cp, uint32_t *sink,
                                                           long long n, uint32_t q4) {
    dthru_body<2, 4>(sp, cp, sink, n, q4);
}

// Exact decode of the fragment-ordered planes back to a row-major bf16 matrix (exceptions -> Wa; the host
// scatters the exception list afterwards). One thread per (tile, step, lane).
extern "C" __global__ void czk_decode(const uint8_t *__restrict__ sp, const uint8_t *__restrict__ cp,
                                      uint16_t *__restrict__ o, int N, int K, uint32_t q4) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int J = K >> 5;
    if (i >= (long long)(N / 16) * J * 32) return;
    const int lane = (int)(i & 31);
    const long long tj = i >> 5;
    const int j = (int)(tj % J);
    const int T = (int)(tj / J);
    const uint4 s = *(const uint4 *)(sp + i * 16);
    const uint2 c = *(const uint2 *)(cp + i * 8);
    uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
    dec4<1, false>(s.x, c.x, q4, a00, a02);
    dec4<1, true>(s.y, c.x, q4, a01, a03);
    dec4<1, false>(s.z, c.y, q4, a10, a12);
    dec4<1, true>(s.w, c.y, q4, a11, a13);
    const int g = lane >> 2, t = lane & 3;
    // group w = 2h + rsel: row 16T + g + 8 rsel, cols 32j + 8t + 4h + [0, 4)
    uint32_t grp[4][2] = {{a00, a02}, {a01, a03}, {a10, a12}, {a11, a13}};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int h = w >> 1, rs = w & 1;
        const size_t row = (size_t)T * 16 + g + 8 * rs;
        const size_t col = (size_t)j * 32 + t * 8 + h * 4;
        uint32_t *dst = (uint32_t *)(o + row * K + col);
        dst[0] = grp[w][0];
        dst[1] = grp[w][1];
    }
}
