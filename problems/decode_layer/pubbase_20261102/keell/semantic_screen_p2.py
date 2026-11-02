"""CPU interpreter checks of actual candidate boundary code; not CUDA validation."""
import pathlib, importlib.util, os, ast, hashlib, json, py_compile
root=pathlib.Path(__file__).resolve().parent
p=root/'cand_keell_p2.py'
s=p.read_text(); tree=ast.parse(s)
py_compile.compile(str(p),cfile=str(root/'__pycache__/cand_keell_p2.validation.pyc'),doraise=True)
os.environ['TRITON_INTERPRET']='1'
import torch
spec=importlib.util.spec_from_file_location('keell_p2_interpret',p)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
# Test-process-only RN model. Installed Triton 3.6.0 cast_impl invokes
# _convert_float(..., None), which truncates BF16; CUDA fptrunc is RN-even.
# Preserve the first unmodified interpreter failure separately; never patch the
# candidate or any installed package. This validates arithmetic, not GPU numerics.
import triton.runtime.interpreter as ti
import triton.language as tl
orig_convert=ti._convert_float
def rn_convert(x,src,dst,mode):
    if src==tl.float32 and dst==tl.bfloat16:
        return torch.from_numpy(x.copy()).to(torch.bfloat16).view(torch.uint16).numpy()
    return orig_convert(x,src,dst,mode)
ti._convert_float=rn_convert
torch.set_num_threads(1)
torch.manual_seed(2502)
B=lambda x:x.to(torch.bfloat16).float()
def ref(P,stream,gate,post,nxt):
    a=gate.float()/0.3; beta=torch.sigmoid(a); alpha=torch.sqrt(torch.clamp(torch.sigmoid(-a)*(1+beta), min=1.e-3))
    f=B(B(P.float().sum(0))*B(1+post.float()))
    n=B(f*torch.rsqrt(torch.mean(f*f,1,keepdim=True)+1.e-8))
    s2=alpha*stream+beta*n
    h=B(s2*torch.rsqrt(torch.mean(s2*s2,1,keepdim=True)+1.e-5)*B(1+nxt.float()))
    return h,s2
rows=[]
for T,S,dtype,nonzero_tail in [(1,1,torch.float32,False),(1,4,torch.float32,True),(8,1,torch.bfloat16,True),(8,2,torch.float32,True)]:
    part=torch.randn((S,T,8192),dtype=dtype)
    if not nonzero_tail:part[:,:,1024:]=0
    stream=torch.randn((T,8192)); gate=torch.randn(8192).bfloat16();post=(torch.randn(8192)*.1).bfloat16();nxt=(torch.randn(8192)*.1).bfloat16()
    sout=torch.empty_like(stream);hout=torch.empty((T,8192),dtype=torch.bfloat16)
    mod._boundary2[(T,)](part,S,T,8192,stream,gate,gate,post,nxt,sout,hout,USE_PDL=False)
    href,sref=ref(part,stream,gate,post,nxt)
    err=float(torch.max(torch.abs(sout-sref))); herr=float(torch.max(torch.abs(hout.float()-href)))
    assert torch.allclose(sout,sref,atol=2.e-5,rtol=2.e-5), err
    assert torch.allclose(hout.float(),href,atol=.016,rtol=.008),herr
    tail_delta=0.
    if nonzero_tail:
        zero=part.clone();zero[:,:,1024:]=0
        _,sz=ref(zero,stream,gate,post,nxt)
        tail_delta=float(torch.linalg.vector_norm((sout-sz)[:,1024:]))
        assert tail_delta>1,tail_delta
    rows.append(dict(T=T,S=S,dtype=str(dtype),nonzero_tail=nonzero_tail,residual_max_abs_error=err,output_max_abs_error=herr,nonzero_tail_delta_l2=tail_delta))
# Actual final dispatch + real padding; fake only GPU-producing/consuming operations.
class Launch:
    def __init__(self,fn):self.fn=fn
    def __getitem__(self,grid):return self.fn
trace=[]
mod._graft_route=Launch(lambda *a,**k:trace.append('route'))
mod._sl_tile_route=Launch(lambda *a,**k:trace.append('route'))
mod._pool_router_fp32=lambda h,hr,T,st,pick:((torch.zeros((T,4096),dtype=torch.bfloat16),torch.zeros((T,256))),-1)
mod._marlin_experts=lambda xm,wts,lids,st:torch.zeros_like(xm)
mod._boundary1=Launch(lambda *a,**k:trace.append('boundary1'))
class Glue:
    def b1(self,*a):trace.append('boundary1')
mod._graft_glue_module=lambda:Glue()
for T in (1,8):
    for S in (1,4):
        trace.clear()
        def dense(x,w,t,st,name):
            if name=='o':return torch.zeros((1,t,8192),dtype=torch.bfloat16),1
            assert name=='un' and w.shape[0]==1024
            trace.append('sliced_unpooler')
            return torch.ones((S,t,1024),dtype=torch.bfloat16),S
        mod.dense=dense
        def b2(P,s,t,nu,*a,**k):
            assert P.shape==(S,T,8192) and s==S and nu==8192
            assert torch.all(P[:,:,:1024]==1) and torch.count_nonzero(P[:,:,1024:])==0
            trace.append('full_boundary2')
        mod._boundary2=Launch(b2)
        state=dict(graft={k:torch.zeros(8192) for k in ('pre1','alpha1','beta1')},
          o=torch.zeros((8192,1024)),unpool_slice=torch.empty((1024,4096)),unpool=torch.empty((0,0)),
          bank=object(),ma_ok=False,moe_pick={},bias=torch.zeros(256),g_preexp=torch.zeros(4096),gate1=torch.zeros(8192),g_preffn=torch.zeros(8192),gate2=torch.zeros(8192),g_postffn=torch.zeros(8192),g_next=torch.zeros(8192))
        mod._after_attention(dict(stream=torch.zeros((T,8192)),local_start=torch.tensor(0)),state,torch.zeros((T,1024)),None,T)
        assert trace==['boundary1','route','sliced_unpooler','full_boundary2'],trace
        rows.append(dict(dispatch_T=T,dispatch_S=S,trace=trace.copy(),padded_width=8192))
for name in ('_sl_cluster_after_attention','_sl_tile_after_attention','_gle_after_attention'):
    try:getattr(mod,name)(None,None,None,None,1)
    except RuntimeError as e: assert str(e).startswith('N2b:')
    else:raise AssertionError(name)
result=dict(verdict='PASS',candidate_md5=hashlib.md5(p.read_bytes()).hexdigest(),ast=True,py_compile=True,gpu_launches=0,interpreter_pdls_tested=False,test_harness_bf16_rn_model=True,rows=rows)
(root/'P2_SEMANTIC_SCREEN.json').write_text(json.dumps(result,indent=2)+'\n')
print('CPU interpreter and dispatch PASS:',len(rows),'cases',flush=True)
