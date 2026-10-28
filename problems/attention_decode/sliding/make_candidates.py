#!/usr/bin/env python3
"""Measured phase-0 followups, all UNTESTED until HANDOFF lists gates.
Apache-2.0 attribution remains in every generated standalone candidate.
"""
from pathlib import Path
from make_lab import src, replace, write, HERE

# Ring+placement variants: leave full kernels and small grids on their original module.
# This is a resource-based dispatch range, independent of scored shape IDs.
route='''
_SLIDING_MOD = None
_LAB_FLAGS = ("-DOKC_STN=DEPTH", "-DNP_ONE_SM=1")

def _sliding_module():
    global _SLIDING_MOD
    if _SLIDING_MOD is None:
        _SLIDING_MOD = _build(tag="_ring", flags=_LAB_FLAGS)
    return _SLIDING_MOD


def _sliding_route(data):
    cfg = data["config"]
    reqs = cfg["batch"] * (cfg["num_kv_heads"] // 2)
    sms = _num_sms(data["qkv"].device)
    # At least four splits/request avoids a mostly-empty SM wave at large batches.
    # Very small grids have no steady tile stream to hide, so retain the baseline.
    return bool(cfg["window"]) and 8 <= reqs <= sms // 4

'''
entry='''    if _sliding_route(data):
        cfg=data["config"]
        reqs=cfg["batch"]*(cfg["num_kv_heads"]//2)
        n=max(1,_num_sms(data["qkv"].device)//reqs)
        return _launch(data,_mod=_sliding_module(),n_splits=n,flat=0,cs=0,ncl=1,nc=1,coop=0)
    return _launch(data)
'''
for depth in (4,6):
    s=src
    # > half of Hopper's 228 KiB per-SM shared memory: exactly one CTA can reside.
    # Per-request kernels only; full/flat use the baseline module instead.
    s=replace(s,'  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;',
              '''#ifndef NP_ONE_SM
#define NP_ONE_SM 0
#endif
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024;
  const int sm_n = NP_ONE_SM ? std::max((int)sizeof(Smem<L, false>) + 1024, 116*1024) : (int)sizeof(Smem<L, false>) + 1024;''')
    s=replace(s,'def kernel_fn(data: Inputs) -> torch.Tensor:',route.replace('DEPTH',str(depth))+'\ndef kernel_fn(data: Inputs) -> torch.Tensor:')
    s=replace(s,'    return _launch(data)\n',entry)
    write(f'ring{depth}',s)

# First alternate finalization prototype: distributed release flags, one designated
# finalizer. Cooperative launch supplies a forward-progress guarantee for its wait.
s=src
s=replace(s,'  constexpr bool MRG2 = OKC_MERGE2;', '  constexpr bool MRG2 = OKC_MERGE2;')
anchor='  if ((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) {\n    // flat cooperative mode:'
ready='''#if defined(NP_READY) && NP_READY
  // NP_READY: writer threads publish FP32 atomics through the CTA barrier above;
  // warp 0 publishes a per-split release flag. The finalizer acquires EVERY flag,
  // then a CTA barrier makes those acquires visible to all output writers.
  // There are no TMA/async-proxy accesses to these flags or to the merge workspace.
  // p.resident == -1 is set only after host residency checks + cooperative launch.
  if constexpr (!FLAT) {
    if (p.resident == -1) {
      const int active = fdiv_i(n_keys + chunk - 1, chunk);
      int* flags = p.ws_cnt + 4096 + bp * p.n_splits;
      if (tid == 0) asm volatile("st.release.gpu.global.s32 [%0], 1;" :: "l"(flags + blockIdx.x) : "memory");
      if (blockIdx.x == 0) {
        if (tid < 32) {
          for (int peer = tid; peer < active; peer += 32) {
            int value;
            SPIN_T0;
            do {
              asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(value) : "l"(flags + peer) : "memory");
              SPIN_CHECK;
            } while (value != 1);
          }
          __syncwarp();
        }
        __syncthreads();
        DBG(4);
        fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
        __syncthreads();
        for (int peer = tid; peer < p.n_splits; peer += NT) flags[peer] = 0;
        DBG(5);
      }
      return true;
    }
  }
#endif
'''
s=replace(s,anchor,ready+anchor)
# Preprocessor opt-in: only the new sliding module can set the special residency marker.
s=replace(s,'  if (cl || pdl) {\n    // cluster dims', '''#ifndef NP_READY
#define NP_READY 0
#endif
  if (NP_READY && p.window && !p.flat && !cl && !q.coop && p.nc == 1 &&
      (long long)grid.x * grid.y * grid.z <= 4096) {
    int occ_ready=0;
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_ready,kern,Cfg<L,false>::NTX,sm)==cudaSuccess,
                "NP_READY occupancy query failed");
    if ((long long)grid.x * grid.y * grid.z <= (long long)occ_ready * nsm) {
      q.resident=-1;
      void* args[]={&q};
      const auto err=cudaLaunchCooperativeKernel((const void*)kern,grid,dim3(Cfg<L,false>::NTX),args,sm,stream);
      TORCH_CHECK(err==cudaSuccess,"NP_READY cooperative launch failed: ",cudaGetErrorString(err));
      return;
    }
  }
  if (cl || pdl) {
    // cluster dims''')
# Stage only this module for sliding kernels; full path retains stock generated CUDA.
# Device branch has p.resident==0 in the full and baseline module.
r='''
_SLIDING_MOD = None
_LAB_FLAGS = ("-DNP_READY=1",)

def _sliding_module():
    global _SLIDING_MOD
    if _SLIDING_MOD is None:
        _SLIDING_MOD = _build(tag="_ready", flags=_LAB_FLAGS)
    return _SLIDING_MOD

'''
s=replace(s,'def kernel_fn(data: Inputs) -> torch.Tensor:',r+'\ndef kernel_fn(data: Inputs) -> torch.Tensor:')
s=replace(s,'    return _launch(data)\n','''    if data["config"]["window"]:
        cfg=data["config"]
        pairs=cfg["num_kv_heads"]//2
        plan=_plan(cfg["batch"],pairs,cfg["q_len"],cfg["window"],data["page_table"].shape[1],cfg["page_size"],data["qkv"].device)
        plan.update(_TUNED.get((cfg["batch"],cfg["q_len"],True,pairs),{}))
        if plan["cs"] <= 1:
            return _launch(data,_mod=_sliding_module(),**dict(plan,nc=1,coop=0))
    return _launch(data)
''')
write('ready',s)

# Isolate the finalizer choice from the new flag protocol. Q8 baseline dispatch
# normally uses the distributed cooperative epilogue; ready also changes that.
# last uses ONLY the existing last-arriver atomic counter and fin_nc1.
last_route='''
def _last_plan(data):
    cfg=data["config"]
    pairs=cfg["num_kv_heads"]//2
    plan=_plan(cfg["batch"],pairs,cfg["q_len"],cfg["window"],data["page_table"].shape[1],cfg["page_size"],data["qkv"].device)
    plan.update(_TUNED.get((cfg["batch"],cfg["q_len"],True,pairs),{}))
    return dict(plan,nc=1,coop=0) if plan["cs"] <= 1 else None

'''
last_entry='''    if data["config"]["window"]:
        plan=_last_plan(data)
        if plan is not None:
            return _launch(data,**plan)
    return _launch(data)
'''
last=replace(src,'def kernel_fn(data: Inputs) -> torch.Tensor:',last_route+'\ndef kernel_fn(data: Inputs) -> torch.Tensor:')
last=replace(last,'    return _launch(data)\n',last_entry)
write('last',last)

# Group all four q8 output passes' independent loads before their arithmetic.
# Row mapping, FP32 arithmetic, BF16 rounding, stores and every fence are intact.
# More live registers may lose; this is an experiment, not a measured improvement.
fin=replace(last,'  constexpr int GP = PASSES >= 2 ? 2 : 1;', '''#ifndef NP_FIN_GROUP
#define NP_FIN_GROUP 2
#endif
  constexpr int GP = PASSES >= NP_FIN_GROUP ? NP_FIN_GROUP : PASSES;
  static_assert(PASSES % GP == 0, "finalize groups must cover whole passes");''')
fin_mod='''
_SLIDING_MOD = None
_LAB_FLAGS = ("-DNP_FIN_GROUP=4",)

def _sliding_module():
    global _SLIDING_MOD
    if _SLIDING_MOD is None:
        _SLIDING_MOD = _build(tag="_fin4", flags=_LAB_FLAGS)
    return _SLIDING_MOD

'''
fin=replace(fin,'def kernel_fn(data: Inputs) -> torch.Tensor:',fin_mod+'\ndef kernel_fn(data: Inputs) -> torch.Tensor:')
fin=replace(fin,'            return _launch(data,**plan)','            return _launch(data,_mod=_sliding_module(),**plan)')
write('fin4',fin)
print('generated ring4, ring6, ready, last, fin4; NONE frozen')
