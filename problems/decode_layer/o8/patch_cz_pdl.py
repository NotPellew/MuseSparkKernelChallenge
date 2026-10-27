"""LAB o8-cz2 (information only): lskc with an optional PDL mode 2 (as the layer's lsk mode 2: griddepcontrol.wait at
kernel start, then launch_dependents), so compressed qkv keeps the qkv -> SL overlap the board's qkv lsk mode 2 has.
x is read with coherent loads (ld.global, memory clobber) instead of ld.global.nc (PDL lesson: data written by the
predecessor). New lab variants: cz_qkv2 (qkv compressed, PDL 2), cz_all2 (pooler/unpooler compressed as the table
says + qkv compressed with PDL 2). usage: python patch_cz_pdl.py <lab file> <out>"""
import sys

s = open(sys.argv[1]).read()


def rep(old, new, n=1):
    global s
    c = s.count(old)
    assert c == n, (c, old[:100])
    s = s.replace(old, new)


cz0 = s.index('_CZ_SRC = r"""')
cz1 = s.index('\n"""\n', cz0)
cu = s[cz0:cz1]


def crep(old, new, n=1):
    global cu
    c = cu.count(old)
    assert c == n, (c, old[:100])
    cu = cu.replace(old, new)


crep('''  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));''',
     '''  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");''')
crep('''           const int* __restrict__ xent, const int* __restrict__ xoff, int cap, uint32_t q4, float neg_wa) {''',
     '''           const int* __restrict__ xent, const int* __restrict__ xoff, int cap, uint32_t q4, float neg_wa, int pdl) {''')
crep('''  extern __shared__ float smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  int rank = 0;''', '''  extern __shared__ float smem[];
  // lab o8-cz2: PDL mode 2 = wait for the predecessor before any load, then let the dependents launch
  if (pdl >= 2) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (pdl == 2) asm volatile("griddepcontrol.launch_dependents;" :::);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  int rank = 0;''')
crep('''           const void* xent, const void* xoff, int cap, uint32_t q4, float neg_wa, cudaStream_t stream) {''',
     '''           const void* xent, const void* xoff, int cap, uint32_t q4, float neg_wa, int pdl, cudaStream_t stream) {''')
crep('''  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3((unsigned)(N / (RBW * 16) * S), (unsigned)((M + NB * 8 - 1) / (NB * 8)), 1);''',
     '''  cudaLaunchAttribute at[2];
  cfg.gridDim = dim3((unsigned)(N / (RBW * 16) * S), (unsigned)((M + NB * 8 - 1) / (NB * 8)), 1);''')
crep('''  cfg.attrs = at;
  cfg.numAttrs = S > 1 ? 1 : 0;
  e = cudaLaunchKernelEx(&cfg, kern, (const uint4*)wp, (const __nv_bfloat16*)x, out, M, N, K, S, evict,
                         (const int*)xent, (const int*)xoff, cap, q4, neg_wa);''',
     '''  int na = S > 1 ? 1 : 0;
  if (pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  e = cudaLaunchKernelEx(&cfg, kern, (const uint4*)wp, (const __nv_bfloat16*)x, out, M, N, K, S, evict,
                         (const int*)xent, (const int*)xoff, cap, q4, neg_wa, pdl);''')
crep('''                    double neg_wa, int64_t stream) {''', '''                    double neg_wa, int64_t pdl, int64_t stream) {''')
crep('''      (float)neg_wa, (cudaStream_t)stream);''', '''      (float)neg_wa, (int)pdl, (cudaStream_t)stream);''')
crep('''  return lskc_launch(var, wp, x, out, M, N, K, S, evict, minsmem, 0, 0, 0, 0, 0.0, stream);''',
     '''  return lskc_launch(var, wp, x, out, M, N, K, S, evict, minsmem, 0, 0, 0, 0, 0.0, 0, stream);''')
s = s[:cz0] + cu + s[cz1:]
rep('''                    double neg_wa, int64_t stream);
int64_t lskc_occupancy''', '''                    double neg_wa, int64_t pdl, int64_t stream);
int64_t lskc_occupancy''')
rep('''def _cz_run(cfg, x, lc, n):
    var, s, ev, mins = cfg''', '''def _cz_run(cfg, x, lc, n, pdl=0):
    var, s, ev, mins = cfg[:4]''')
rep('''                                 ent.data_ptr(), off.data_ptr(), cap, lc["q4"], lc["neg_wa"],
                                 torch.cuda.current_stream().cuda_stream)''',
    '''                                 ent.data_ptr(), off.data_ptr(), cap, lc["q4"], lc["neg_wa"], int(pdl),
                                 torch.cuda.current_stream().cuda_stream)''')
rep('''            return _cz_run(choice[1], x, lc, w.shape[0])''',
    '''            return _cz_run(choice[1], x, lc, w.shape[0], (choice[1][4] if len(choice[1]) > 4 else 0) if pdl else 0)''')
rep('''    var, s, ev, mins = cfg
    nb, rbw, d = CZ_LSKC_VARS[var]
    if not (m <= LSK_MAX_ROWS''', '''    var, s, ev, mins = cfg[:4]
    nb, rbw, d = CZ_LSKC_VARS[var]
    if not (m <= LSK_MAX_ROWS''')
rep('''        if "qkv" in subs:
            cands.append(("cz_all", dict(base, **subs)))
            cands.append(("cz_qkv", dict(base, qkv=subs["qkv"])))''',
    '''        if "qkv" in subs:
            q2 = ("lskc", tuple(subs["qkv"][1][:4]) + (2,), subs["qkv"][2])
            cands.append(("cz_all2", dict(base, **dict(subs, qkv=q2))))
            cands.append(("cz_qkv2", dict(base, qkv=q2)))
            cands.append(("cz_qkv", dict(base, qkv=subs["qkv"])))''')
open(sys.argv[2], "w").write(s)
print("ok", sys.argv[2])
