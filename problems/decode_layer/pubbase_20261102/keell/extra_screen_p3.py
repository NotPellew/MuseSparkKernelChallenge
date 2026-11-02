import sys, pathlib, importlib.util, json, hashlib, sysconfig, tempfile, traceback, time, types
repo=pathlib.Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge')
p=pathlib.Path(sys.argv[1]).resolve() if len(sys.argv)>1 else repo/'problems/decode_layer/pubbase_20261102/keell/cand_keell_p.py'
receipt=p.parent/'extra_preflight_p3.json'
spec=importlib.util.spec_from_file_location('preflight',repo/'dev/tools/preflight.py');pf=importlib.util.module_from_spec(spec);spec.loader.exec_module(pf)
import torch, torch.utils.cpp_extension as ce
torch.cuda.get_device_capability=lambda *a,**k:(9,0)
records=[]
# TVM is unavailable locally: parse host wrappers against a declaration-only TensorView.
# Device code and launch instantiations stay verbatim; no host binding/link validation is claimed.
tvm_shim='''
namespace tvm { namespace ffi {
struct Device { int device_type; int device_id; };
struct TensorView {
 void* data_ptr() const; long long size(int) const; Device device() const;
}; }}
extern "C" void* TVMFFIEnvGetStream(int,int);
'''
def capture(name, cpp_sources=None, cuda_sources=None, extra_cuda_cflags=None, **kwargs):
    src=pf.cuda_text(cuda_sources,bool(kwargs.get('no_implicit_headers')))
    is_tvm='#include <tvm/ffi/' in src
    if is_tvm:
        src=src.replace('#include <tvm/ffi/container/tensor.h>',tvm_shim).replace('#include <tvm/ffi/extra/c_env_api.h>','')
    flags=pf.filter_flags(extra_cuda_cflags)
    records.append({'tag':tag,'name':name,'src_text':src,'flags':flags,'tvm_host_declaration_shim':is_tvm})
    return pf.Stub()
ce.load_inline=capture
mock=types.ModuleType('tvm_ffi');mockcpp=types.ModuleType('tvm_ffi.cpp')
mockcpp.load_inline=capture;mock.cpp=mockcpp
sys.modules['tvm_ffi']=mock;sys.modules['tvm_ffi.cpp']=mockcpp
spec=importlib.util.spec_from_file_location('keell_extra',p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
mod.load_inline=capture
with tempfile.TemporaryDirectory(prefix='keell_extra_',dir=p.parent/'p3_local_tmp') as tmp:
 w=pathlib.Path(tmp);shim=pf.make_shim(w)
 for tag,fn in [('moe_sc6',lambda:mod._ma_ext(tuple(mod.MOE_DEFINES)+mod._MA_SFX_IF_PRMT+('-DOKC_SC6W=1',))),
                ('moe_b4_sc6',lambda:mod._ma_ext(tuple(mod.MOE_DEFINES)+('-DOKC_B4FIN=1',)+mod._MA_SFX_IF_PRMT+('-DOKC_SC6W=1',))),
                ('moe_b4_plain',lambda:mod._ma_ext(tuple(mod.MOE_DEFINES)+('-DOKC_B4FIN=1',)+mod._MA_SFX_IF_PRMT)),
                ('moe_sc6_off',lambda:mod._ma_ext(tuple(mod.MOE_DEFINES)+mod._MA_SFX_IF_PRMT+('-DOKC_SC6OFF=1',))),
                ('moe_b4_sc6_off',lambda:mod._ma_ext(tuple(mod.MOE_DEFINES)+('-DOKC_B4FIN=1',)+mod._MA_SFX_IF_PRMT+('-DOKC_SC6OFF=1',))),
                ('gle_fp32',mod._gle_ext),('de_qkv',mod._de_ext),('router_fp32',mod._router_fp32_ext),
                ('graft_b1',mod._graft_glue_module),('graft_b2',mod._graft_b2_module),('sl_b1',mod._sl_cluster_module)]:
  fn()
 incs=[f'-I{x}' for x in ce.include_paths('cuda')]+[f'-I{sysconfig.get_path("include")}']
 results=[]
 for i,r in enumerate(records):
  src=w/f'{i}.cu';src.write_text(r.pop('src_text'));(p.parent/'p3_sources'/f'{r["tag"]}.cu').write_bytes(src.read_bytes())
  key=hashlib.sha256(src.read_bytes()+repr(r['flags']).encode()).hexdigest()
  j=dict(r,key=key,src=str(src),cubin=str(w/f'{i}.cubin'),nvcc=pf.find_nvcc(),cuobjdump=pf.find_cuobjdump(),incs=incs,shim=str(shim))
  print('compile',r['tag'],flush=True)
  avail=int(next(l.split()[1] for l in pathlib.Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))
  assert avail>=10485760, avail
  r['MemAvailable_kB']=avail
  got=pf.compile_one(j);r.update(got);results.append(r)
  print(r['tag'],'PASS' if got['ok'] else 'FAIL',got['seconds'],got['errors'],flush=True)
 out={'candidate_md5':hashlib.md5(p.read_bytes()).hexdigest(),'nvcc':pf.find_nvcc(),'compile_processes':len(results),'gpu_launches':0,'tvm_host_binding_tested':False,'builds':results}
 out['verdict']='PASS' if all(r['ok'] for r in results) else 'FAIL'
 receipt.write_text(json.dumps(out,indent=2)+'\n')
 print('VERDICT',out['verdict'],flush=True)

sys.exit(0 if out['verdict']=='PASS' else 1)
