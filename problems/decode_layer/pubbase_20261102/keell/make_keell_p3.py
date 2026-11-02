"""Exact-base, no-overwrite p3 synchronization repair generator."""
import pathlib, hashlib, json, difflib
root=pathlib.Path(__file__).resolve().parent
base=root/'cand_keell_p2.py'; dest=root/'cand_keell_p3.py'
assert hashlib.md5(base.read_bytes()).hexdigest()=='9d218a411f2c55f4914443be2d1aa5a2'
s=base.read_text(); changes=[]
def patch(label, old, new, count=1):
 global s
 assert s.count(old)==count, (label,s.count(old),count)
 changes.append(dict(label=label,line_at_patch_time=[s[:m].count('\n')+1 for m in [s.index(old)]],occurrences=count,old=old,new=new))
 s=s.replace(old,new)
patch('v3 header','# NotPellew v2: real BF16 attention boundaries, completed Gluon GEMM casts,\n# and full-row post-gather boundary-2; no zero-tail norm precomputation.','# NotPellew v3: WGS proxy fences, shared-slot WAR, predicate-only MFIN waits,\n# checked resident cooperative launches with PDL; attention/dense slot repairs.\n# Retains v2 BF16 boundaries and full-row post-gather boundary-2.')
patch('WGS x consumer global proxy handoff','      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(mf_da(p, S) + j * 16 + st) < 8) __nanosleep(32); }\n      uint64_t* bar', '      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(mf_da(p, S) + j * 16 + st) < 8) __nanosleep(32); }\n      asm volatile("fence.proxy.async.global;\\n" ::: "memory");  // acquired xA/xB publication -> TMA\n      uint64_t* bar')
patch('WGS all xA writers before publication','      if (d[k]) *d[k] = v[k];\n  }\n  CTA_SYNC();','      if (d[k]) *d[k] = v[k];\n  }\n  asm volatile("fence.proxy.async.global;\\n" ::: "memory");  // every xA writer, before CTA publication\n  CTA_SYNC();')
old='''#endif
  }
}
template <bool PB>
__device__ __forceinline__ void wgs_flush'''
new='''#endif
  }
  if (!PB) asm volatile("fence.proxy.async.global;\\n" ::: "memory");  // every xB writer (direct and split finish)
}
template <bool PB>
__device__ __forceinline__ void wgs_flush'''
patch('WGS all xB writers, direct and split finish',old,new)
patch('WGS all-lane weight-slot WAR','''      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free''','''      } else {
        asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive1(S.bars + BW_E + ws);  // all lanes' code/scale reads precede slot reuse''')
patch('B4FIN and WGSFINSS predicate-only MFIN','for (int n = 0; ld_acquire(cp) < target && n < 4000000; ++n) { if (OKC_MFS) __nanosleep(OKC_MFS); }','while (ld_acquire(cp) < target) { if (OKC_MFS) __nanosleep(OKC_MFS); }',2)
a=s.index('  static bool attr = false;', s.index('void okc_run('))
b=s.index('\n}\n',a)
old=s[a:b]
new='''  const size_t sm = okc_smem_bytes();
  const cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
  const cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
  TORCH_CHECK(e0 == cudaSuccess && e1 == cudaSuccess, "WGS smem attribute failed: ",
              cudaGetErrorString(e0 != cudaSuccess ? e0 : e1));
  int occ0 = 0, occ1 = 0, dev = -1, nsm = 0, coop = 0;
  const cudaError_t o0 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ0, okc::moe_fused<false>, okc::NTL, sm);
  const cudaError_t o1 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ1, okc::moe_fused<true>, okc::NTL, sm);
  TORCH_CHECK(o0 == cudaSuccess && o1 == cudaSuccess && occ0 >= 1 && occ1 >= 1,
              "WGS requires resident CTAs with actual block size and dynamic smem");
  TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess && dev == x.get_device(), "WGS device mismatch");
  TORCH_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && nsm > 0,
              "WGS SM count query failed");
  TORCH_CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess && coop,
              "WGS requires cooperative-launch support");
  const int occ = p.M >= OKC_BIGM ? occ1 : occ0;
  TORCH_CHECK(grid > 0 && grid <= (int64_t)nsm * occ, "WGS grid exceeds cooperative residency: ", grid,
              " > ", (int64_t)nsm * occ);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(okc::NTL);
  cfg.dynamicSmemBytes = sm;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attrs[2] = {};
  int na = 0;
  if (g_okc_pdl) {
    attrs[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[na++].val.programmaticStreamSerializationAllowed = 1;
  }
  attrs[na].id = cudaLaunchAttributeCooperative;
  attrs[na++].val.cooperative = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = na;
  const cudaError_t err = p.M >= OKC_BIGM ? cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p)
                                         : cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
  TORCH_CHECK(err == cudaSuccess, "WGS cooperative launch failed: ", cudaGetErrorString(err));'''
patch('WGS checked per-device occupancy, grid bound, cooperative plus optional PDL',old,new)
# Attention's L=1 readers finish MMA use first; L=8 also has generic V conversion reads.
patch('attention L1 shared slot release','''    if constexpr (WS) {   // this warp is done with the stage
      __syncwarp();''','''    if constexpr (WS) {   // this warp is done with the stage
      fence_proxy_async();  // all generic shared reads precede producer refill
      __syncwarp();''')
patch('attention L8 shared slot release','''    if constexpr (WS) {   // K (wgmma) and V (conversion) of the stage are consumed
      if (OKC_XP_ARRALL''','''    if constexpr (WS) {   // K (wgmma) and V (conversion) of the stage are consumed
      fence_proxy_async();  // WGMMA completion alone does not order generic V reads
      __syncwarp();
      if (OKC_XP_ARRALL''')
# The two early releases are ahead of register arithmetic, unlike the fully consumed late releases.
patch('dense main early shared weight release','''    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    if (dg == 3)''','''    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");  // all generic weight reads precede async slot refill
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    if (dg == 3)''')
patch('dense SK2 early shared x/weight release','''      if (UPW == 1 && uu == 0) {
        __syncwarp();''','''      if (UPW == 1 && uu == 0) {
        asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");  // all LDS/LDSM complete before async slot refill
        __syncwarp();''')
# Actual attention grid-barrier instances also need a cooperative launch; clusters use their own barriers.
patch('attention cooperative launch selection','  if (cl || pdl) {','''  const bool cooperative = q.coop && !cl;
  if (cooperative) {
    int dev = -1, nsm_now = 0, occ_now = 0, coop = 0;
    TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess, "attention device query failed");
    TORCH_CHECK(cudaDeviceGetAttribute(&nsm_now, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && nsm_now > 0,
                "attention SM count query failed");
    TORCH_CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess && coop,
                "attention requires cooperative-launch support");
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) == cudaSuccess,
                "attention selected-kernel smem attribute failed");
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_now, kern,
                p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm) == cudaSuccess && occ_now > 0 &&
                (long long)grid.x * grid.y * grid.z <= (long long)occ_now * nsm_now,
                "attention grid exceeds actual cooperative residency");
  }
  if (cl || pdl || cooperative) {''')
# This exact small block only occurs in attention (MoE now uses attrs).
patch('attention launch attribute capacity','    cudaLaunchAttribute attr[2];','    cudaLaunchAttribute attr[3] = {};')
patch('attention cooperative attribute and checked extended launch','''    cfg.attrs = attr;
    cfg.numAttrs = na;
    cudaLaunchKernelEx(&cfg, kern, q);''','''    if (cooperative) {
      attr[na].id = cudaLaunchAttributeCooperative;
      attr[na++].val.cooperative = 1;
    }
    cfg.attrs = attr;
    cfg.numAttrs = na;
    const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, q);
    TORCH_CHECK(err == cudaSuccess, "attention extended launch failed: ", cudaGetErrorString(err));''')
assert len(s.encode()) < 1000000
with dest.open('x') as f:f.write(s)
(root/'P3_CHANGES.json').write_text(json.dumps(changes,indent=2)+'\n')
(root/'cand_keell_p3.diff').write_text(''.join(difflib.unified_diff(base.read_text().splitlines(True),s.splitlines(True),fromfile=base.name,tofile=dest.name)))
print(dest.name,hashlib.md5(dest.read_bytes()).hexdigest(),dest.stat().st_size)
