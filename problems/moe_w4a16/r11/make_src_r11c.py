"""moe_cuda_src_r11.py (in place) += XR 3: shared x ring with 3 slots (lookahead 2 super-steps).
XR 1: per-warp ring, 2 slots; XR 2: shared per k-slice group, 2 slots; XR 3: shared, 3 slots."""
import sys
p = sys.argv[1]
src = open(p).read()
def sub(old, new, n=1):
    global src
    assert src.count(old) == n, (old[:80], src.count(old))
    src = src.replace(old, new)
sub("""      if constexpr (XR > 0) {
        if constexpr (XR == 2) {   // shared ring: this super-step's copies (all RBG warps) landed; previous slot free
          cp_wait<0>();
          named_bar(1 + ks, RBG * 32);
        }
        // next super-step's x into the other slot (XR 1: this lane's own 8 chunks per tile; XR 2: chunks j % RBG == r)
        const uint32_t nsl = xring + (uint32_t)(((xsg + 1) & 1) * NTS * 4096) + (uint32_t)lane * 16u;
        if (!last_ss) {
#pragma unroll
          for (int n = 0; n < W; n++)
#pragma unroll
            for (int j = 0; j < 8; j++)
              if (XR == 1 || j % RBG == r) cp_async_x<XCG>(nsl + n * 4096 + j * 512, xs[n] + (8 + j) * 32);
        } else if (tl + 1 < my_nt) {
#pragma unroll
          for (int n = 0; n < NTS; n++)
#pragma unroll
            for (int j = 0; j < 8; j++)
              if (XR == 1 || j % RBG == r) cp_async_x<XCG>(nsl + n * 4096 + j * 512, xpn[n] + (c_begin + j) * 32);
        }
        cp_commit();
        if constexpr (XR == 1) cp_wait<1>();
      }
      const uint32_t csl = xring + (uint32_t)((xsg & 1) * NTS * 4096) + (uint32_t)lane * 16u;""",
"""      constexpr int XSL = XR == 3 ? 3 : 2;   // x ring slots (lookahead XSL - 1 super-steps)
      if constexpr (XR > 0) {
        if constexpr (XR >= 2) {   // shared ring: this super-step's copies (all RBG warps) landed; oldest slot free
          cp_wait<XSL - 2>();
          named_bar(1 + ks, RBG * 32);
        }
        // super-step xsg + XSL - 1 into slot (xsg + XSL - 1) % XSL (XR 1: the lane's own 8 chunks per tile;
        // XR 2/3: the chunks j % RBG == r of every tile, for all RBG warps of the k-slice group)
        const int ahead = ss0 + i + XSL - 1;   // super-step index inside this task (>= NSS: the next task)
        const uint32_t nsl = xring + (uint32_t)(((xsg + XSL - 1) % XSL) * NTS * 4096) + (uint32_t)lane * 16u;
        if (ahead < NSS) {
#pragma unroll
          for (int n = 0; n < W; n++)
#pragma unroll
            for (int j = 0; j < 8; j++)
              if (XR == 1 || j % RBG == r) cp_async_x<XCG>(nsl + n * 4096 + j * 512, xs[n] + ((XSL - 1) * 8 + j) * 32);
        } else if (tl + 1 < my_nt) {
#pragma unroll
          for (int n = 0; n < NTS; n++)
#pragma unroll
            for (int j = 0; j < 8; j++)
              if (XR == 1 || j % RBG == r)
                cp_async_x<XCG>(nsl + n * 4096 + j * 512, xpn[n] + (c_begin + (ahead - NSS) * 8 + j) * 32);
        }
        cp_commit();
        if constexpr (XR == 1) cp_wait<1>();
      }
      const uint32_t csl = xring + (uint32_t)((xsg % XSL) * NTS * 4096) + (uint32_t)lane * 16u;""")
sub("""  if constexpr (XR > 0) {   // x ring: super-step 0 of the first task into slot 0
    const int c_begin = ks * NSS * 8;
    const uint32_t sl = xring + (uint32_t)lane * 16u;
#pragma unroll
    for (int n = 0; n < NT8; n++)
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (XR == 1 || j % RBG == r) cp_async_x<XCG>(sl + n * 4096 + j * 512, xp[n] + (c_begin + j) * 32);
    cp_commit();""", """  if constexpr (XR > 0) {   // x ring: super-steps 0 .. XSL-2 of the first task into slots 0 .. XSL-2 (NSS >= 2)
    constexpr int XSL = XR == 3 ? 3 : 2;
    static_assert(NSS >= XSL - 1, "x ring prologue stays inside the first task");
    const int c_begin = ks * NSS * 8;
#pragma unroll
    for (int q = 0; q < XSL - 1; q++) {
      const uint32_t sl = xring + (uint32_t)(q * NT8 * 4096) + (uint32_t)lane * 16u;
#pragma unroll
      for (int n = 0; n < NT8; n++)
#pragma unroll
        for (int j = 0; j < 8; j++)
          if (XR == 1 || j % RBG == r) cp_async_x<XCG>(sl + n * 4096 + j * 512, xp[n] + (c_begin + q * 8 + j) * 32);
      cp_commit();
    }""")
sub("""    xring = (uint32_t)__cvta_generic_to_shared(smem + off)
            + (uint32_t)((XR == 1 ? (int)(threadIdx.x >> 5) : (int)(threadIdx.x >> 5) / RBG) * 2 * NT8 * 4096);""",
    """    xring = (uint32_t)__cvta_generic_to_shared(smem + off)
            + (uint32_t)((XR == 1 ? (int)(threadIdx.x >> 5) : (int)(threadIdx.x >> 5) / RBG) * (XR == 3 ? 3 : 2) * NT8 * 4096);""")
sub("""  if (v.dss / 1024) b = ((b + 15) & ~(size_t)15) + (size_t)(v.dss / 1024 == 1 ? v.nw : v.ks) * 2 * v.nt8 * 4096;   // r11 x ring""",
    """  if (v.dss / 1024) b = ((b + 15) & ~(size_t)15) + (size_t)(v.dss / 1024 == 1 ? v.nw : v.ks) * (v.dss / 1024 == 3 ? 3 : 2) * v.nt8 * 4096;   // r11 x ring""")
open(p, "w").write(src)
print("patched", p)
