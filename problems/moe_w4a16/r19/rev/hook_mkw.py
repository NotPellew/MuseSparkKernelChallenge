"""Review copies of an r19 file: local twin (MKW_LOCAL_S = 4 so the mkw rings fit sm_120's 99 KB) plus review-only mkw
hooks, inert unless the MKW_REV* environment variable is set when the module is built:
  MKW_REVSLOW      slow producer: K1 CTAs with blockIdx % 5 == 2 sleep ~40 us before each task
  MKW_REVNOSTEPBAR racecheck positive control: the per-k64-step __syncthreads in mkw_pass removed
  MKW_REVNOTASKBAR racecheck positive control: the __syncthreads at the start of each task removed
usage: python hook_mkw.py <in.py> <out.py>"""
import sys
src = open(sys.argv[1]).read()


def rep(old, new, count=1):
    global src
    assert src.count(old) == count, (old[:80], src.count(old))
    src = src.replace(old, new)


rep("""    const bool wf = first && a.pdl != 0;
    first = false;""", """    const bool wf = first && a.pdl != 0;
    first = false;
#if defined(MKW_REVSLOW)
    if (GATED && (blockIdx.x % 5) == 2) __nanosleep(40000);
#endif""")
rep("""    __syncthreads();     // stage k complete for every thread; every warpgroup is past step k-1's wait<1> (k-2 done)""",
    """#if !defined(MKW_REVNOSTEPBAR)
    __syncthreads();     // stage k complete for every thread; every warpgroup is past step k-1's wait<1> (k-2 done)
#endif""")
rep("""  __syncthreads();  // every warp is done with the previous task's stages (its wgmma groups waited, its lds done)""",
    """#if !defined(MKW_REVNOTASKBAR)
  __syncthreads();  // every warp is done with the previous task's stages (its wgmma groups waited, its lds done)
#endif""")
rep('''def _mkw_source():
    lines = []''', '''def _mkw_source():
    _rev = "".join(f"#define {k} 1\\n" for k in ("MKW_REVSLOW", "MKW_REVNOSTEPBAR", "MKW_REVNOTASKBAR") if os.environ.get(k))
    return _rev + _mkw_source0()


def _mkw_source0():
    lines = []''')
src = src.rstrip("\n") + "\nMKW_LOCAL_S = 4   # local twin (review copy)\n"
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2])
