"""LAB ONLY. Proxy for a _boundary1 1:n split into the T <= 32 pooler prologue.

Reads cand_vj_np2w.py. Writes:
  v_b1rm.py   np2w + _boundary1 removed at T <= 32 (persistent s1/h, NP_ABL_RM). CUDA unchanged.
  v_b1px.py   that, plus a dummy chain in the sk2/sk2f producer after griddepcontrol.wait and
              before the first x TMA. Pooler only (N == 4096, M <= 32). Flags are zeroed by the
              o-proj sk2 kernel (N == 8192, K == 1024), which already runs earlier in the same graph.
              No cross-call state, no extra launch, so the pooler's PDL predecessor stays the o kernel.

The four load-bearing fence.proxy.async.shared::cta sites are not edited. Never submit these files.

usage: python3 problems/decode_layer/rebase/lab/make_b1proxy.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
NP2W = HERE.parent / "cand_vj_np2w.py"
NP2W_MD5 = "f94e8b59fd6080533f379383e6506085"

WAIT_X = """\
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (!(dgv & 4))
      for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, (gs0 + st) * UPS);"""

WAIT_X_PX = """\
  }  // LAB b1px: end the tid-0 weight issue so every thread can take the chain
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (N == 4096 && M <= 32 && M > 0) b1px_chain(M);   // pooler / fused pooler only
  if (tid == 0) {
    if (!(dgv & 4))
      for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, (gs0 + st) * UPS);"""

CHAIN = r'''
// LAB b1px (make_b1proxy.py): stand-in for a _boundary1 1:n split. Not a real epilogue.
// Each pooler CTA, after the PDL wait and before the first x TMA:
//   (a) reads 4 * 256 fp32 partials per token (one L2-cached round trip),
//   (b) stores a dummy 64-column slice,
//   (c) thread 0 does one red.release.gpu.global.add.s32 on a single arrival counter,
//   (d) thread 0 acquire-spins on that one address until the count reaches the grid.
// o-proj (N == 8192, K == 1024) zeros that one int at entry, before its own launch_dependents,
// so the pooler's griddepcontrol.wait observes a fresh zero. 1 s timeout: never wedge the GPU.
__device__ __noinline__ void b1px_chain(int M) {
  float* part = d_b1px_part;
  int* flags = d_b1px_flags;
  if (part == nullptr || flags == nullptr) return;
  const int ncta = (int)gridDim.x;
  if (ncta <= 0 || ncta > 512) return;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  constexpr int NPART = 4 * 256;
  float acc = 0.f;
  for (int t = 0; t < M; ++t) {
    const float* row = part + (size_t)t * NPART;
    for (int i = tid; i < NPART; i += nt) {
      float v;
      asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(row + i));
      acc += v;
    }
  }
  float* sl = d_b1px_slice + ((size_t)blockIdx.x * 32) * 64;
  for (int t = 0; t < M; ++t)
    for (int c = tid; c < 64; c += nt) {
      float* p = sl + (size_t)t * 64 + c;
      asm volatile("st.global.f32 [%0], %1;" :: "l"(p), "f"(acc) : "memory");
    }
  __syncthreads();
  if (tid == 0)
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(flags), "r"(1) : "memory");
  if (tid == 0) {
    unsigned long long t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    for (;;) {
      int v;
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(flags) : "memory");
      if (v >= ncta) break;
      unsigned long long now;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
      if (now - t0 > 1000000000ull) {
        if (blockIdx.x == 0) printf("b1px timeout got %d / %d\n", v, ncta);
        break;
      }
      __nanosleep(64);
    }
  }
  __syncthreads();
}

__device__ __noinline__ void b1px_zero_flags(int N, int K) {
  int* flags = d_b1px_flags;
  if (flags == nullptr || N != 8192 || K != 1024 || blockIdx.x != 0 || threadIdx.x != 0) return;
  asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(flags), "r"(0) : "memory");
}

'''

SETTER = """
__device__ float* d_b1px_part = nullptr;
__device__ float* d_b1px_slice = nullptr;
__device__ int* d_b1px_flags = nullptr;

void sk2_set_b1px(at::Tensor part, at::Tensor slice, at::Tensor flags) {
  float* p = part.data_ptr<float>();
  float* s = slice.data_ptr<float>();
  int* f = flags.data_ptr<int>();
  cudaMemcpyToSymbol(d_b1px_part, &p, sizeof(p));
  cudaMemcpyToSymbol(d_b1px_slice, &s, sizeof(s));
  cudaMemcpyToSymbol(d_b1px_flags, &f, sizeof(f));
}
"""

RM_HELPERS = '''
# ---- LAB b1rm (lab/make_b1proxy.py): remove _boundary1 at T <= 32. Never submitted. ----
import os as _b1rm_os
_ABL_RM = int(_b1rm_os.environ.get("NP_ABL_RM", "0"))
_ABL_ON = [True]
_B1RM_BUFS = {}


def _b1rm_bufs(data, T, dev):
    key = (T, int(data["stream"].data_ptr()))
    got = _B1RM_BUFS.get(key)
    if got is None:
        got = (torch.empty((T, HIDDEN), device=dev, dtype=torch.float32),
               torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16))
        _B1RM_BUFS[key] = got
    return got


'''

PX_HELPERS = '''
# ---- LAB b1px buffers (o-proj zeros the flags; the pooler chain reads part). Never submitted. ----
_B1PX = True
_B1PX_READY = {}


def _b1px_bind(dev):
    if dev in _B1PX_READY:
        return
    part = torch.empty(32 * 1024, device=dev, dtype=torch.float32)
    part.normal_()
    sl = torch.empty(512 * 32 * 64, device=dev, dtype=torch.float32)
    flags = torch.zeros(512, device=dev, dtype=torch.int32)
    bfp__get_ext().sk2_set_b1px(part, sl, flags)
    _B1PX_READY[dev] = (part, sl, flags)


'''


def must(s, a, b, n=1):
    c = s.count(a)
    if c != n:
        sys.exit(f"{c}x (want {n}): {a[:100]!r}")
    return s.replace(a, b)


def removal(src):
    src = must(src, "def _after_attention(data, state, o_in, gate, T):",
               RM_HELPERS + "def _after_attention(data, state, o_in, gate, T):")
    src = must(src,
               "    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)\n",
               "    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)\n"
               "    if (_ABL_RM & 1) and T <= 32:\n"
               "        s1, h = _b1rm_bufs(data, T, dev)\n")
    src = must(src,
               "        _boundary1[(T,)](P, S, T, data[\"stream\"], state[\"gate1\"], state[\"gate1\"], state[\"g_preffn\"], s1, h,\n"
               "                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))\n",
               "        if not ((_ABL_RM & 1) and T <= 32) or _ABL_ON[0]:\n"
               "            _boundary1[(T,)](P, S, T, data[\"stream\"], state[\"gate1\"], state[\"gate1\"], state[\"g_preffn\"], s1, h,\n"
               "                             num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))\n")
    return src


def proxy(src):
    fences = src.count("fence.proxy.async.shared::cta")
    src = must(src, WAIT_X, WAIT_X_PX)
    anchor = ("template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,\n"
              "          bool PK, bool FUSE>\n"
              "__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)\n"
              "sk2_kernel(")
    src = must(src, anchor, CHAIN + anchor)
    src = must(src,
               "  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n"
               "  // CL = 2: a cluster of two CTAs shares a row block; each streams one half of K, rank 1 hands its sums to rank 0\n",
               "  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n"
               "  b1px_zero_flags(N, K);   // LAB b1px: o-proj (N 8192, K 1024) only; no-op otherwise\n"
               "  // CL = 2: a cluster of two CTAs shares a row block; each streams one half of K, rank 1 hands its sums to rank 0\n")
    src = must(src, "void sk2_set_pdl(int64_t n) { g_sk2_pdl = (int)n; }\n",
               "void sk2_set_pdl(int64_t n) { g_sk2_pdl = (int)n; }\n" + SETTER)
    src = must(src, "void sk2_set_pdl(int64_t n);\n",
               "void sk2_set_pdl(int64_t n);\nvoid sk2_set_b1px(torch::Tensor part, torch::Tensor slice, torch::Tensor flags);\n")
    src = must(src, "'void sk2_set_pdl(int64_t) {}')",
               "'void sk2_set_pdl(int64_t) {}\\n'"
               "'void sk2_set_b1px(at::Tensor, at::Tensor, at::Tensor) {}')")
    src = must(src, 'functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl"],',
               'functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl", "sk2_set_b1px"],')
    src = must(src, 'name=f"np2w_dl_okc_bf16proj_v86y4_{arch}"',
               'name=f"np2b1px3_dl_okc_bf16proj_v86y4_{arch}"')
    src = must(src, "    dev = o_in.device\n",
               "    dev = o_in.device\n"
               "    if _B1PX:\n"
               "        _b1px_bind(dev)\n")
    src = must(src, "def _after_attention(data, state, o_in, gate, T):",
               PX_HELPERS + "def _after_attention(data, state, o_in, gate, T):")
    if src.count("fence.proxy.async.shared::cta") != fences:
        sys.exit("fence.proxy.async.shared::cta count changed")
    for mark in ("NotPellew h1 K2 (x reads of the slot)", "NotPellew h1 K2 (fused router stage)"):
        if src.count(mark) != 1:
            sys.exit(f"fence marker missing: {mark}")
    return src


def main():
    raw = NP2W.read_bytes()
    digest = hashlib.md5(raw).hexdigest()
    if digest != NP2W_MD5:
        sys.exit(f"np2w md5 {digest} != {NP2W_MD5}")
    src = raw.decode()
    rm = removal(src)
    px = proxy(rm)
    banner = "# LAB ONLY, generated by rebase/lab/make_b1proxy.py (do not submit). Base cand_vj_np2w.py.\n"
    (HERE / "v_b1rm.py").write_text(banner + rm)
    (HERE / "v_b1px.py").write_text(banner + px)
    print("v_b1rm", len(banner + rm), "v_b1px", len(banner + px))


if __name__ == "__main__":
    main()
