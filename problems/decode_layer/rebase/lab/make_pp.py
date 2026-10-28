"""LAB: prefetch piggyback (orchestrator 2026-10-28 ~11:00 UTC; CLAIMED: the HBM-idle windows under the latency-bound
kernels can be filled without slowing them if the prefetch comes from extra CTAs of the SAME launch on idle SMs).

lab/v_pp_{e,o,op}.py = cand_vj_np2c.py with:
- attention (ATT7): a one-shot host setter np_set_pp(a, na, b, nb, n). The next attention launch, if its grid is 1-D,
  non-flat and not clustered (the sliding single-request instances: decode 1 sliding grid 32, verify 1 sliding grid
  33), gets up to n extra CTAs, capped at one CTA per SM in total. Extra CTAs (blockIdx.x >= pp_x0) issue
  cp.async.bulk.prefetch.L2 for their slice of [a, a + na) and [b, b + nb) from warp 0, then return at kernel
  entry, before any shared memory, barrier, counter or PDL wait. The real CTAs, the coop / unev / occupancy
  decisions (all taken on the real grid) and the finalize counters (per request, they count splits with keys,
  never CTAs) are unchanged. Extra CTAs have the highest block indices, so they are dispatched last.
- kernel_fn: before the agent attention launch at T <= 32, arm the setter for this file's mode:
    e   extra CTAs with nothing to prefetch (control: the cost of the extra CTAs alone)
    o   the o projection's sk2 weight stream (12.6 MB, the next kernel's weights)
    op  o's stream + the first 16 MB of the fused pooler / router kernel's pooler stream (stage-major: the head is
        the first stages of every CTA)
  NP_PP_MODE (env) overrides the file's mode; NP_PP_N (env, default 100) is the extra CTA count.
Only the attention extension is renamed (np2c_muse_att -> np2pp_muse_att); every other build is np2c's.
usage: python3 problems/decode_layer/rebase/lab/make_pp.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
NP2C_MD5 = "ef265935566ed8d2a51754311754e448"
s = (HERE.parent / "cand_vj_np2c.py").read_text()
if hashlib.md5(s.encode()).hexdigest() != NP2C_MD5:
    sys.exit("cand_vj_np2c.py is not the np2c this generator was written for")


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:110]!r}")
    s = s.replace(old, new)


# 1. Params fields
sub("""  CUtensorMap tpt;      // producer mode: the page table as one int32 vector, 64-entry boxes (zero past the end)
};""", """  CUtensorMap tpt;      // producer mode: the page table as one int32 vector, 64-entry boxes (zero past the end)
  // NotPellew pp (lab): CTAs with blockIdx.x >= pp_x0 (pp_x0 > 0) only prefetch [pp_a, +pp_na) and [pp_b, +pp_nb)
  const unsigned char* pp_a;
  const unsigned char* pp_b;
  long long pp_na, pp_nb;
  int pp_x0;
};""")
# 2. the prefetch role, before the kernel
sub("""template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {""",
    """// NotPellew pp (lab): this extra CTA's slice of a region, 16 KB bulk L2 prefetches from warp 0 (fire and forget)
__device__ __forceinline__ void np_pp_region(const unsigned char* base, long long nb, int i, int n, int lane) {
  if (base == nullptr || nb <= 0) return;
  const long long per = (((nb + n - 1) / n) + 15) & ~15LL;
  const long long s0 = (long long)i * per, e0 = nb < s0 + per ? nb : s0 + per;
  for (long long o = s0 + (long long)lane * 16384; o < e0; o += 32LL * 16384) {
    const long long len = e0 - o < 16384 ? e0 - o : 16384;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(base + o), "r"((unsigned)len) : "memory");
  }
}
template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {""")
sub("""  const int pair = blockIdx.z;
  DBG(0);""", """  const int pair = blockIdx.z;
  if (p.pp_x0 > 0 && (int)blockIdx.x >= p.pp_x0) {   // NotPellew pp (lab): a prefetch-only CTA, gone before any sync
    if (threadIdx.x < 32) {
      const int i = (int)blockIdx.x - p.pp_x0, n = (int)gridDim.x - p.pp_x0;
      np_pp_region(p.pp_a, p.pp_na, i, n, (int)threadIdx.x);
      np_pp_region(p.pp_b, p.pp_nb, i, n, (int)threadIdx.x);
    }
    return;
  }
  DBG(0);""")
# 3. host: one-shot setter, grid extension in launch()
sub("""static int g_np_coopl = 0;
""", """static int g_np_coopl = 0;
// NotPellew pp (lab): one-shot prefetch piggyback for the next attention launch (np_set_pp)
static int g_np_pp_n = 0, g_np_pp_used = 0;
static const unsigned char* g_np_pp_a = nullptr;
static const unsigned char* g_np_pp_b = nullptr;
static long long g_np_pp_na = 0, g_np_pp_nb = 0;
void np_set_pp(int64_t a, int64_t na, int64_t b, int64_t nb, int64_t n) {
  g_np_pp_a = reinterpret_cast<const unsigned char*>(a); g_np_pp_na = (long long)(na & ~15LL);
  g_np_pp_b = reinterpret_cast<const unsigned char*>(b); g_np_pp_nb = (long long)(nb & ~15LL);
  g_np_pp_n = (int)n;
}
int64_t np_pp_used() { return (int64_t)g_np_pp_used; }
""")
sub("""  const bool coopl = g_np_coopl && q.coop && !cl;   // NotPellew h1 K3: this grid waits on a grid barrier
""", """  // NotPellew pp (lab): extra prefetch-only CTAs after the real ones (1-D, non-flat, unclustered grids; at most one
  // CTA per SM in total, so a cooperative grid stays resident). Every decision above used the real grid.
  q.pp_x0 = 0; q.pp_a = nullptr; q.pp_b = nullptr; q.pp_na = 0; q.pp_nb = 0;
  g_np_pp_used = 0;
  if (g_np_pp_n > 0) {
    if (!p.flat && !cl && cs <= 1 && grid.y == 1 && grid.z == 1 && (int)grid.x < nsm) {
      const int extra = std::min(g_np_pp_n, nsm - (int)grid.x);
      q.pp_x0 = (int)grid.x;
      q.pp_a = g_np_pp_a; q.pp_na = g_np_pp_na; q.pp_b = g_np_pp_b; q.pp_nb = g_np_pp_nb;
      grid.x += (unsigned)extra;
      g_np_pp_used = extra;
    }
    g_np_pp_n = 0;
  }
  const bool coopl = g_np_coopl && q.coop && !cl;   // NotPellew h1 K3: this grid waits on a grid barrier
""")
sub("""  memset(&p.tpt, 0, sizeof(p.tpt));
  const bool pdl = ((tma >> 16) & 1) && major >= 9;""", """  memset(&p.tpt, 0, sizeof(p.tpt));
  p.pp_a = nullptr; p.pp_b = nullptr; p.pp_na = 0; p.pp_nb = 0; p.pp_x0 = 0;   // NotPellew pp (lab): launch() sets them
  const bool pdl = ((tma >> 16) & 1) && major >= 9;""")
sub("""         int64_t tma);
\"\"\"
_ATT7 = None""", """         int64_t tma);
void np_set_pp(int64_t a, int64_t na, int64_t b, int64_t nb, int64_t n);
int64_t np_pp_used();
\"\"\"
_ATT7 = None""")
sub('''        _ATT7 = load_inline(name=f"np2c_muse_att_v298w1_{arch}", cpp_sources=ATT7_CPP_SRC, cuda_sources=ATT7_CUDA_SRC,
                            functions=["run"],''', '''        _ATT7 = load_inline(name=f"np2pp_muse_att_v298w1_{arch}", cpp_sources=ATT7_CPP_SRC, cuda_sources=ATT7_CUDA_SRC,
                            functions=["run", "np_set_pp", "np_pp_used"],''')
# 4. Python: arm the setter before the agent attention launch
sub('''def kernel_fn(data, state):
    cfg = data["config"]''', '''import os as _pp_os
NP_PP_N = int(_pp_os.environ.get("NP_PP_N", "100"))
NP_PP_POOL_MB = 16


def _np_pp_arm(state, T):
    """NotPellew pp (lab): arm the next attention launch's prefetch piggyback (T <= 32; the C++ side takes it only for
    1-D sliding grids and clears it at that launch either way)."""
    mode = _pp_os.environ.get("NP_PP_MODE", NP_PP_MODE)
    if mode == "off" or T > 32 or state.get("bfp") is None:
        return
    sk = state["bfp"]["sk2"]
    a = na = b = nb = 0
    if mode in ("o", "op"):
        wo = sk[bfp__sk2_name("o", T)][1]
        a, na = wo.data_ptr(), wo.numel() * wo.element_size()
    if mode == "op" and "pooler" in sk:
        wp = sk["pooler"][1]
        b, nb = wp.data_ptr(), min(wp.numel() * wp.element_size(), NP_PP_POOL_MB << 20)
    _att7().np_set_pp(a, na, b, nb, NP_PP_N)


_NP_PP_SEEN = set()


def _np_pp_log(cfg, T):
    """NotPellew pp (lab): NP_PP_LOG=1 prints, once per shape, how many extra CTAs the attention launch got."""
    if _pp_os.environ.get("NP_PP_LOG", "0") != "1" or T > 32:
        return
    key = (cfg["batch"], cfg["q_len"], cfg["window"])
    if key not in _NP_PP_SEEN:
        _NP_PP_SEEN.add(key)
        print(f"[pp] mode {_pp_os.environ.get('NP_PP_MODE', NP_PP_MODE)} B={key[0]} L={key[1]} window={key[2]} T={T}: "
              f"{_att7().np_pp_used()} extra CTAs", flush=True)


def kernel_fn(data, state):
    cfg = data["config"]''')
sub('''        try:
            o_in = _decode_attention7(data, state, qkv)''', '''        try:
            _np_pp_arm(state, T)   # NotPellew pp (lab)
            o_in = _decode_attention7(data, state, qkv)
            _np_pp_log(cfg, T)''')
for mode in ("e", "o", "op"):
    v = s.replace("import os as _pp_os\n", f"import os as _pp_os\nNP_PP_MODE = {mode!r}   # NotPellew pp (lab): this file's arm\n", 1)
    (HERE / f"v_pp_{mode}.py").write_text(v)
    print(f"wrote v_pp_{mode}.py md5 {hashlib.md5(v.encode()).hexdigest()}")
