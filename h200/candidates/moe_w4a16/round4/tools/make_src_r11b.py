"""moe_cuda_src_r11.py (in place) += XR 2: the x super-step ring shared by the RBG warps of a k-slice group (per CTA:
KS groups x 2 slots x NT8 x 4 KB): warp r copies chunks j with j % RBG == r (lane L copies the 16-B piece lane L of every
warp reads), so x is fetched once per CTA instead of once per warp. Per super-step: cp.async.wait_group 0 (own copies
of this super-step) -> bar.sync(1 + ks, RBG*32) (everyone's copies landed and visible; everyone finished the previous
super-step, so its slot may be refilled) -> issue the next super-step into the other slot -> compute."""
import sys
p = sys.argv[1]
src = open(p).read()
def sub(old, new, n=1):
    global src
    assert src.count(old) == n, (old[:80], src.count(old))
    src = src.replace(old, new)
sub("""DEV void cp_commit() {""", """DEV void named_bar(int id, int nthreads) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(nthreads) : "memory"); }
DEV void cp_commit() {""")
sub("""      if constexpr (XR > 0) {
        // next super-step's x into the other slot (this lane's own 8 chunks per tile), then wait for this one's
        const uint32_t nsl = xring + (uint32_t)(((xsg + 1) & 1) * NTS * 4096) + (uint32_t)lane * 16u;
        if (!last_ss) {
#pragma unroll
          for (int n = 0; n < W; n++)
#pragma unroll
            for (int j = 0; j < 8; j++) cp_async_x<XCG>(nsl + n * 4096 + j * 512, xs[n] + (8 + j) * 32);
        } else if (tl + 1 < my_nt) {
#pragma unroll
          for (int n = 0; n < NTS; n++)
#pragma unroll
            for (int j = 0; j < 8; j++) cp_async_x<XCG>(nsl + n * 4096 + j * 512, xpn[n] + (c_begin + j) * 32);
        }
        cp_commit();
        cp_wait<1>();
      }""", """      if constexpr (XR > 0) {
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
      }""")
sub("""  if constexpr (XR > 0) {   // x ring: super-step 0 of the first task into slot 0
    const int c_begin = ks * NSS * 8;
    const uint32_t sl = xring + (uint32_t)lane * 16u;
#pragma unroll
    for (int n = 0; n < NT8; n++)
#pragma unroll
      for (int j = 0; j < 8; j++) cp_async_x<XCG>(sl + n * 4096 + j * 512, xp[n] + (c_begin + j) * 32);
    cp_commit();""", """  if constexpr (XR > 0) {   // x ring: super-step 0 of the first task into slot 0
    const int c_begin = ks * NSS * 8;
    const uint32_t sl = xring + (uint32_t)lane * 16u;
#pragma unroll
    for (int n = 0; n < NT8; n++)
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (XR == 1 || j % RBG == r) cp_async_x<XCG>(sl + n * 4096 + j * 512, xp[n] + (c_begin + j) * 32);
    cp_commit();""")
sub("""    xring = (uint32_t)__cvta_generic_to_shared(smem + off) + (uint32_t)((threadIdx.x >> 5) * 2 * NT8 * 4096);""",
    """    // XR 1: one ring per warp; XR 2: one ring per k-slice group (warp / RBG)
    xring = (uint32_t)__cvta_generic_to_shared(smem + off)
            + (uint32_t)((XR == 1 ? (int)(threadIdx.x >> 5) : (int)(threadIdx.x >> 5) / RBG) * 2 * NT8 * 4096);""")
sub("""  if (v.dss / 1024) b = ((b + 15) & ~(size_t)15) + (size_t)v.nw * 2 * v.nt8 * 4096;   // r11 x ring""",
    """  if (v.dss / 1024) b = ((b + 15) & ~(size_t)15) + (size_t)(v.dss / 1024 == 1 ? v.nw : v.ks) * 2 * v.nt8 * 4096;   // r11 x ring""")
open(p, "w").write(src)
print("patched", p)
