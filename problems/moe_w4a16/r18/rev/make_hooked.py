"""Make test copies of cand_r17_fe.py with review-only hooks (inert unless their MOE_REV* macro is set via env):
  REVSLOW   slow producer: in K1 DFL builds every 5th CTA sleeps 40 us before each task
  REVSLOWW  slow stores: in K1 DFL builds, warps != 0 of every 3rd CTA sleep 80 us before their epilogue stores
  REVNOPOLL negative control: K2 wait_ready returns at once (no acquire poll)
  REVNOBAR  negative control: the DFL flush's __syncthreads removed (warp 0 may release before other warps stored)
  REVNOXBAR racecheck positive control: x-ring named barrier removed
usage: python make_hooked.py <cand_r17_fe.py> <out.py> [a4small]"""
import sys

src = open(sys.argv[1]).read()


def rep(old, new, count=1):
    global src
    assert src.count(old) == count, (old, src.count(old))
    src = src.replace(old, new)


rep("""DEV void wait_ready(const int* p, int need) {
  if (ld_acquire_gpu(p) >= need) return;""", """DEV void wait_ready(const int* p, int need) {
#if defined(MOE_REVNOPOLL) && MOE_REVNOPOLL
  return;
#endif
  if (ld_acquire_gpu(p) >= need) return;""")
rep("""  for (int tl = 0; tl < my_nt; tl++) {
    const TaskInfo ti = decode_task(s_int, task_of<LH>(s_int, tl, G), NRBG);
    const __nv_bfloat16* xpn[NT8];""", """  for (int tl = 0; tl < my_nt; tl++) {
    const TaskInfo ti = decode_task(s_int, task_of<LH>(s_int, tl, G), NRBG);
#if defined(MOE_REVSLOW) && MOE_REVSLOW
    if (DF == 2 && GATED && a.dflow && (blockIdx.x % 5) == 2) __nanosleep(40000);
#endif
    const __nv_bfloat16* xpn[NT8];""")
rep("""  } else if (ks == 0) {
    const float gs = a.gsc[ti.e];""", """  } else if (ks == 0) {
#if defined(MOE_REVSLOWW) && MOE_REVSLOWW
    if (DF == 2 && GATED && a.dflow && (threadIdx.x >> 5) != 0 && (blockIdx.x % 3) == 1)
      for (int q = 0; q < 4; q++) __nanosleep(20000);
#endif
    const float gs = a.gsc[ti.e];""")
rep("""      if (tl >= t_first) {
        __syncthreads();   // every warp's inter stores of tasks 0 .. tl precede warp 0's fence""", """      if (tl >= t_first) {
#if !(defined(MOE_REVNOBAR) && MOE_REVNOBAR)
        __syncthreads();   // every warp's inter stores of tasks 0 .. tl precede warp 0's fence
#endif""")
rep("""          cp_wait<XSL - 2>();
          named_bar(1 + ks, RBG * 32);""", """          cp_wait<XSL - 2>();
#if !(defined(MOE_REVNOXBAR) && MOE_REVNOXBAR)
          named_bar(1 + ks, RBG * 32);
#endif""")
src += """

# ---- review-only test hooks (env -> compiled-in macros)
import os as _os
FEATURES = dict(FEATURES)
for _k in ("REVSLOW", "REVSLOWW", "REVNOPOLL", "REVNOBAR", "REVNOXBAR"):
    if _os.environ.get("MOE_" + _k):
        FEATURES[_k] = 1
"""
if len(sys.argv) > 3 and sys.argv[3] == "a4small":
    src += """
# a4 DFL entry (FE's bucket 256 / 512 config) forced onto buckets 8 and 32, where its smem fits sm_120 (bs <= 38)
DEFAULTS[8] = DEFAULTS[256]
DEFAULTS[32] = DEFAULTS[256]
"""
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2])
