"""Test-only copy of a decode candidate (cand_o10i*_frozen.py / cand_o10j*_frozen.py) with the review's slow-producer
hook compiled in: every 5th DFL K1 CTA sleeps 40 us before each task, so a K2 that does not wait for its counters
really reads `inter` early (the same hook as o13/_local_o10i_slow.py, without its inert NOPOLL block).
usage: python o13/make_o10j_slowhook.py <cand.py> <out.py>"""
import sys

src = open(sys.argv[1]).read()


def rep(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old[:80])
    src = src.replace(old, new)


rep('_ms_CUDA_SRC = r"""\n', '_ms_CUDA_SRC = r"""#define MOE_DFSLOW 1\n\n')
rep("""    const TaskInfo ti = decode_task(s_int, task_of<LH>(s_int, tl, G), NRBG);
    const __nv_bfloat16* xpn[NT8];""", """    const TaskInfo ti = decode_task(s_int, task_of<LH>(s_int, tl, G), NRBG);
#if defined(MOE_DFSLOW) && MOE_DFSLOW
    if (DF && GATED && a.dflow && (blockIdx.x % 5) == 2) __nanosleep(40000);
#endif
    const __nv_bfloat16* xpn[NT8];""")
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2])
