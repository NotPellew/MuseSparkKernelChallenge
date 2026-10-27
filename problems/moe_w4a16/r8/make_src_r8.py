"""moe_cuda_src_r8.py = moe_cuda_src_r6.py +
 (1) FIX: K3 (and the fused-combine tail) read y with an asm-volatile ld.global.cg, so the loads can never be scheduled
     above griddepcontrol.wait. With plain loads through `const float* __restrict__ y` nvcc emits LDG.CONSTANT
     (invariant) loads and, after the duplicate-expert change, hoisted one of them above ACQBULK in the sm_90 build:
     K3 read y before K2 had finished -> H200 self-test failures at bs=40 (rel err ~0.5) in r5a/r6c8/r6_c3t.
 (2) cp.async ring with <= 2 stages unrolled again (as r4, whose S=2 variants won bs128/256 in C6 1ec77642334349b1);
     deeper rings keep r5's compact runtime stage index."""
import sys
src = open(sys.argv[1]).read()
out = sys.argv[2]
def sub(old, new, n=1):
    global src
    assert src.count(old) == n, (old, src.count(old))
    src = src.replace(old, new)
sub('DEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" :::); }',
    'DEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" :::); }\n'
    '// data written by the previous kernel of the PDL chain: volatile asm load, never reordered above griddep_wait()\n'
    'DEV float4 ld_dep_f4(const float4* p) {\n'
    '  float4 r;\n'
    '  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory");\n'
    '  return r;\n'
    '}')
sub('  constexpr int UNR = CPA ? 1 : DSS;',
    '  constexpr int UNR = (CPA && DSS > 2) ? 1 : DSS;   // r8: rings of <= 2 stages unrolled (compile-time slots)')
sub('        ring.consume_cpa(ss0 % DSS, lane, wv4, sc);',
    '        ring.consume_cpa(UNR == 1 ? ss0 % DSS : i, lane, wv4, sc);')
sub('ring.issue_dyn(CPA ? ss0 % DSS : i, a,', 'ring.issue_dyn((CPA && UNR == 1) ? ss0 % DSS : i, a,')
sub('        const float4 y = __ldcg(y4 + s * (HD / 4) + i);', '        const float4 y = ld_dep_f4(y4 + s * (HD / 4) + i);', 2)
K3_OLD = """  float z[8][8];
  float ss[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    ss[s] = 0.f;
    if (lid[s]) {
      const float4* yp = reinterpret_cast<const float4*>(y + ((size_t)t * 8 + s) * HD) + tid * 2;
      const float4 v0 = yp[0], v1 = yp[1];
      z[s][0] = v0.x * n0.x; z[s][1] = v0.y * n0.y; z[s][2] = v0.z * n0.z; z[s][3] = v0.w * n0.w;
      z[s][4] = v1.x * n1.x; z[s][5] = v1.y * n1.y; z[s][6] = v1.z * n1.z; z[s][7] = v1.w * n1.w;
#pragma unroll
      for (int i = 0; i < 8; i++) ss[s] += z[s][i] * z[s][i];
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) z[s][i] = 0.f;
    }
  }
"""
K3_NEW = """  float z[8][8];
  float ss[8];
  // every y load first (volatile asm after griddep_wait: never hoisted above it, all 16 issued back to back)
#pragma unroll
  for (int s = 0; s < 8; s++) {
    float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0;
    if (lid[s]) {
      const float4* yp = reinterpret_cast<const float4*>(y + ((size_t)t * 8 + s) * HD) + tid * 2;
      v0 = ld_dep_f4(yp);
      v1 = ld_dep_f4(yp + 1);
    }
    z[s][0] = v0.x; z[s][1] = v0.y; z[s][2] = v0.z; z[s][3] = v0.w;
    z[s][4] = v1.x; z[s][5] = v1.y; z[s][6] = v1.z; z[s][7] = v1.w;
  }
#pragma unroll
  for (int s = 0; s < 8; s++) {
    z[s][0] *= n0.x; z[s][1] *= n0.y; z[s][2] *= n0.z; z[s][3] *= n0.w;
    z[s][4] *= n1.x; z[s][5] *= n1.y; z[s][6] *= n1.z; z[s][7] *= n1.w;
    ss[s] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss[s] += z[s][i] * z[s][i];
  }
"""
sub(K3_OLD, K3_NEW)
open(out, "w").write(src)
print("wrote", out)
