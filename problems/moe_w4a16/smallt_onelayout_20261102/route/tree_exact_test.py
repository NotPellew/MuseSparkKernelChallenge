#!/usr/bin/env python3
"""Per-lane sum-of-squares identity of SOW route mode (p3_sow3) vs Triton's reduction DAGs. Local sm_120, never a timing.

The x comparison in local_route_test.py sees a tree-order error only where it flips a BF16 rounding of x (rare). This
test compares the per-lane FP32 sums themselves, where any order difference shows almost every time:
  T90   rt_sumsq built with OKS_RT_TREE=90 (cut verbatim from the generated cand_keell_p3_sow3.py) vs the DAG of
        Triton's sm_90 JIT build (route/graft_route_sm90jit.ptx, parsed by ptx_dag.py, emitted as __fadd_rn /
        __fmul_rn / __fmaf_rn), bitwise, on 2^22 random lanes (128 BF16 values each).
  T120  the same for OKS_RT_TREE=120 vs the sm_120 DAG (route/graft_route_sm120.ptx).
  C     control: the 90 tree vs the 120 DAG must differ often (the test can see an order difference).
Inputs: random BF16 values with exponents in [-20, 20] / [-60, 60], random finite bit patterns, and rows with zeros.

  OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_MEM=4G dev/gpurun .venv-judge/bin/python -I <this file>
"""
import os
import pathlib
import re
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ptx_dag  # noqa: E402

NVCC = "/tmp/okc_cuda_slot/bin/nvcc"
SRC = HERE.parents[2] / "decode_layer" / "pubbase_20261102" / "keell" / "cand_keell_p3_sow3.py"
s = SRC.read_text()
i = s.index("__device__ __forceinline__ float rt_lo(uint32_t w)")
j = s.index("// routing of token t by one warp")
cut = s[i:j]
assert "#if OKS_RT_TREE == 90" in cut and cut.count("#if OKS_RT_TREE == 90") == 1
v90 = cut.replace("#if OKS_RT_TREE == 90", "#if 1")
v120 = cut.replace("#if OKS_RT_TREE == 90", "#if 0")
uw = s[s.index("__device__ __forceinline__ uint32_t rt_word(const uint4& q, int k)"):]
assert "rt_word" in cut  # rt_word / rt_pair / trees are inside the cut


def dag_fn(name, ptx):
    r = ptx_dag.parse(str(HERE / ptx))
    lines, memo = [], {}

    def emit(e):
        if e[0] == "x":
            return f"x[{e[1]}]"
        if e in memo:
            return memo[e]
        a = [emit(t) for t in e[1:]]
        v = f"v{len(lines)}"
        op = {"add": "__fadd_rn({0}, {1})", "mul": "__fmul_rn({0}, {1})", "fma": "__fmaf_rn({0}, {1}, {2})"}[e[0]]
        lines.append(f"  const float {v} = " + op.format(*a) + ";")
        memo[e] = v
        return v
    res = emit(r["k0_root"])
    return f"__device__ __noinline__ float {name}(const float* x) {{\n" + "\n".join(lines) + f"\n  return {res};\n}}\n"


code = ("#include <cstdio>\n#include <cstdint>\n#include <cuda_bf16.h>\n"
        "namespace a {\n" + v90 + "}\nnamespace b {\n" + v120 + "}\n"
        + dag_fn("dag90", "graft_route_sm90jit.ptx") + dag_fn("dag120", "graft_route_sm120.ptx") + r'''
__device__ unsigned long long cnt[8];
__device__ __forceinline__ uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
__device__ __forceinline__ uint16_t rbf(uint32_t h, int mode) {
  const uint32_t m = mix(h);
  if (mode == 0) return (uint16_t)(((m & 1u) << 15) | ((((m >> 1) % 41u) + 107u) << 7) | ((m >> 8) & 127u));   // 2^-20 .. 2^20
  if (mode == 1) return (uint16_t)(((m & 1u) << 15) | ((((m >> 1) % 121u) + 67u) << 7) | ((m >> 8) & 127u));   // 2^-60 .. 2^60
  if (mode == 2) { uint16_t u = (uint16_t)m; if (((u >> 7) & 255u) == 255u) u &= 0xBFFFu; return u; }        // finite patterns
  return (m & 3u) ? 0 : (uint16_t)(((m & 1u) << 15) | ((((m >> 2) % 41u) + 107u) << 7) | ((m >> 9) & 127u));  // mostly zeros
}
__global__ void k(uint32_t base, int mode) {
  const uint32_t id = base + blockIdx.x * blockDim.x + threadIdx.x;
  uint4 q[16];
  float x[128];
  uint32_t h = mix(id * 2654435761u + 977u * (uint32_t)mode);
  for (int r = 0; r < 16; ++r) {
    uint32_t w[4];
    for (int t = 0; t < 4; ++t) {
      h = mix(h + 0x9e3779b9u);
      const uint16_t lo = rbf(h, mode), hi = rbf(h ^ 0x5bd1e995u, mode);
      w[t] = (uint32_t)lo | ((uint32_t)hi << 16);
      x[8 * r + 2 * t] = __uint_as_float((uint32_t)lo << 16);
      x[8 * r + 2 * t + 1] = __uint_as_float((uint32_t)hi << 16);
    }
    q[r] = make_uint4(w[0], w[1], w[2], w[3]);
  }
  const float s90 = a::rt_sumsq(q), s120 = b::rt_sumsq(q);
  const float d90 = dag90(x), d120 = dag120(x);
  if (__float_as_uint(s90) != __float_as_uint(d90)) atomicAdd(&cnt[0], 1ull);
  if (__float_as_uint(s120) != __float_as_uint(d120)) atomicAdd(&cnt[1], 1ull);
  if (__float_as_uint(s90) != __float_as_uint(d120)) atomicAdd(&cnt[2], 1ull);   // control
  atomicAdd(&cnt[3], 1ull);
}
int main() {
  unsigned long long z[8] = {0};
  const char* names[4] = {"exp [-20, 20]", "exp [-60, 60]", "finite bit patterns", "mostly zeros"};
  int fail = 0;
  for (int mode = 0; mode < 4; ++mode) {
    cudaMemcpyToSymbol(cnt, z, sizeof(z));
    for (uint32_t b = 0; b < 4; ++b) k<<<(1u << 20) / 128, 128>>>(b << 20, mode);
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("CUDA error\n"); return 2; }
    unsigned long long c[8];
    cudaMemcpyFromSymbol(c, cnt, sizeof(c));
    printf("%-22s lanes %llu  T90 mismatches %llu  T120 mismatches %llu  control (90 tree vs 120 DAG) differs %llu  %s\n",
           names[mode], c[3], c[0], c[1], c[2], (c[0] || c[1]) ? "FAIL" : "PASS");
    fail |= (c[0] != 0) || (c[1] != 0) || (mode < 2 && c[2] == 0);
  }
  return fail;
}
''')
with tempfile.TemporaryDirectory() as td:
    cu = pathlib.Path(td) / "tree_exact.cu"
    cu.write_text(code)
    (HERE.parent / "local" / "tree_exact_test.cu").write_text(code)
    exe = pathlib.Path(td) / "tree_exact"
    r = subprocess.run([NVCC, "-O3", "-arch=sm_120", "-o", str(exe), str(cu)], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-4000:], r.stderr[-4000:])
        raise SystemExit("nvcc failed")
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    print(r.stdout, end="")
    (HERE.parent / "local" / "tree_exact_test.out").write_text(r.stdout)
    raise SystemExit(r.returncode)
