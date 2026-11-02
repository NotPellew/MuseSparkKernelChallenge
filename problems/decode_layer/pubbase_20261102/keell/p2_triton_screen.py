"""Offline SM90 code-generation screen: no GPU context, no launches."""
import os, pathlib, importlib.util, json, re, time, hashlib, subprocess
root=pathlib.Path(__file__).resolve().parent
import torch, triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource
spec=importlib.util.spec_from_file_location('keell_p2_triton',root/'cand_keell_p2.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
rows=[]
def build(tag,name,sig,const,nw=16,gluon=False):
    avail=int(next(l.split()[1] for l in pathlib.Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))
    assert os.environ['MAX_JOBS']=='1' and avail>=10485760,avail
    utc=subprocess.check_output(['date','-u','+%Y-%m-%d %H:%M:%S UTC'],text=True).strip()
    src=(GluonASTSource if gluon else ASTSource)(getattr(mod,name),signature=sig,constexprs=const)
    t=time.monotonic()
    k=triton.compile(src,target=GPUTarget('cuda',90,32),options={'num_warps':nw,'launch_pdl':True})
    dest=root/'p2_codegen';dest.mkdir(exist_ok=True)
    ptx=k.asm['ptx'];ttgir=k.asm['ttgir']
    (dest/f'{tag}.ptx').write_text(ptx);(dest/f'{tag}.ttgir').write_text(ttgir)
    casts=len(re.findall(r'cvt\.rn\.bf16(?:x2)?\.f32',ptx))
    assert casts>0,(tag,'no retained BF16 RN conversion')
    rows.append(dict(tag=tag,utc=utc,MemAvailable_kB=avail,seconds=time.monotonic()-t,bf16_rn_ptx_instructions=casts,ptx_sha256=hashlib.sha256(ptx.encode()).hexdigest()))
    (root/'P2_TRITON_SCREEN.json').write_text(json.dumps(dict(verdict='RUNNING',triton_version=triton.__version__,candidate_md5=hashlib.md5((root/'cand_keell_p2.py').read_bytes()).hexdigest(),gpu_launches=0,rows=rows),indent=2)+'\n')
    print(tag,'PASS',casts,'BF16 RN instructions',flush=True)
for dtype in ('fp32','bf16'):
    sig={n:('*fp32' if n in ('S1','SOUT') else '*bf16') for n in ('S1','SOUT','A2','B2','GPOST','GNEXT','HOUT')};sig.update(P='*'+dtype,T='i32')
    build('boundary2_'+dtype,'_boundary2',sig,{'S':1,'NU':8192,'USE_PDL':True})
    for post in (True,False):
        sig={n:'*bf16' for n in ('PostW','PreW','Out')};sig.update({n:'*fp32' for n in ('Stream','Alpha','Beta','NewStream')});sig['Branch']='*'+dtype
        for pre in (False,True):
            fn='_graft_row_boundary_pre' if pre else '_graft_row_boundary'
            build(f'gluon_{dtype}_post{post}_preload{pre}',fn,sig,dict(H=8192,F=8192,POST=post,V=4,NW=32),nw=32,gluon=True)
sig={n:'*fp32' for n in ('ACC','ML','GATE','VS')};sig['OUT']='*bf16'
build('attn_combine','_attn_combine',sig,dict(L=1,NSPLIT=4,BM=16,SB=4,NORMGATE=True),nw=4)
sig={n:'*fp32' for n in ('P','INVF','KS','VS','GOUT')};sig.update({n:'*i32' for n in ('POS','LOC')});sig.update({n:'*u8' for n in ('KC','VC','Q8OUT')});sig.update(QOUT='*bf16',T='i32',qk_factor='fp32')
build('qk_prep','_qk_prep',sig,dict(S=4,ROPE=True,USE_PDL=True),nw=4)
out=json.loads((root/'P2_TRITON_SCREEN.json').read_text());out['verdict']='PASS';(root/'P2_TRITON_SCREEN.json').write_text(json.dumps(out,indent=2)+'\n')
print('Triton offline PASS',len(rows),'builds',flush=True)
