import ast,types,time
from pathlib import Path
p=Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0_20261103/out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py')
node=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='_prepare')
state=set(); calls=[]
def selftest(fast,layer,*,full,deadline):
 calls.append((layer.L,full))
 if layer.L==31 and full: raise RuntimeError('self-test T1: planted full-only failure; short gates pass')
 return 'full OK' if full else 'short OK'
g=dict(time=time, _GIVE_UP=[],_FULL_TEST_PASSED=state,PRMT_SCALES=True,SC6_WGS=True,
 _check_layer=lambda *a:None,_check_serving_mode=lambda:None,_kernel_norm_weight=lambda x:1,
 _scales_prmt_exact=lambda *a:True,_sc6_ok=lambda a,b:a=='SC6',
 _kernel_defines=lambda prmt,sc6:(('main','SC6' if sc6 else 'PRMT'),('small','SC6' if sc6 else 'PRMT')),
 _load_kernel=lambda *a:None,_build_weights=lambda *a,**k:[None],_shared=lambda *a:{},
 FastMoe=lambda **kw:types.SimpleNamespace(**kw),torch=types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda *a:None)),
 _check_time=lambda *a:None,_self_test=selftest,logger=types.SimpleNamespace(warning=lambda *a:None,info=lambda *a:None),
 _VARIANT='m0d',_arm_a=lambda:(True,False),_SMALL_T=(9,32),_copy_gib=lambda *a:0)
mod=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
exec(compile(ast.fix_missing_locations(mod),str(p),'exec'),g)
def layer(L):
 return types.SimpleNamespace(L=L,gate_up_proj_weight_scale='SC6' if L==1 else 'PRMT',down_proj_weight_scale=None,
 gate_up_proj=types.SimpleNamespace(device=types.SimpleNamespace(index=0)),local_expert_offset=0,_modules={'post_expert_norm':None})
def attempt(L):
 try: g['_prepare'](layer(L),group_size=16,deadline=time.monotonic()+100,where='test'); return 'FAST'
 except RuntimeError: return 'FALLBACK'
state.clear(); calls.clear(); out=[(L,attempt(L)) for L in (1,2,31)]; print('SERVING_PERSISTENT_CACHE',out,'SWEEPS',calls)
state.clear(); calls.clear(); first=None; out=[]
for L in (1,2,31):
 state.clear()
 if first is not None: state.add(first)
 out.append((L,attempt(L)))
 if L==1: first=next(iter(state))
print('Q1_RESEED_LAYER1_ONLY',out,'SWEEPS',calls)
