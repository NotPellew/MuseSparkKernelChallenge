# SPDX-License-Identifier: Apache-2.0
"""Small source-address proofs and actual Python prepare/dispatch checks.

No C/CUDA compilation, imports of torch/reference/baseline, or tensor allocation.
Source interpretation tests addresses, not compiled PTX arithmetic or accuracy.
"""
import argparse
import ast
from dataclasses import dataclass,replace
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
from types import MappingProxyType
import plan
from source_packet import bindings

HERE=Path(__file__).resolve().parent


def evaluate(expr,**env):
    expr=expr.replace('blockIdx.x','bx').replace('blockIdx.y','by')
    tree=ast.parse(expr.strip(),mode='eval')
    allowed=(ast.Expression,ast.BinOp,ast.UnaryOp,ast.Name,ast.Load,ast.Constant,
             ast.Add,ast.Sub,ast.Mult,ast.FloorDiv,ast.LShift,ast.RShift,ast.BitAnd,ast.USub)
    assert all(isinstance(n,allowed) for n in ast.walk(tree)),expr
    return eval(compile(tree,'<CUDA address expression>','eval'),{'__builtins__':{}},env)


def assign(body,name):
    values=re.findall(r'const int '+name+r'\s*=\s*([^;]+);',body)
    assert values and len(set(values))==1,(name,values)
    return values[0]


def fields():
    text=(HERE/'tiny_o.cu').read_text()
    mma=text.split('void bf16_tiny_o_mma_raw(',1)[1].split('void bf16_tiny_o_simt_raw(',1)[0]
    simt=text.split('void bf16_tiny_o_simt_raw(',1)[1].split('int tiny_o_resolve(',1)[0]
    assert 'k0 += 16' in mma and 'k0 += 256' in simt
    assert 'delta = 16; delta > 0; delta >>= 1' in simt and 'lane == 0' in simt
    assert text.count('warp = threadIdx.x >> 5')==2
    a=[re.search(r'const uint32_t a'+str(i)+r' = pair_bits\(w \+ ([^;]+)\);',mma).group(1) for i in range(4)]
    b=[re.search(r'const uint32_t b'+str(i)+r' = token < m \? pair_bits\(x \+ (.+)\) : 0u;',mma).group(1) for i in range(2)]
    stores={reg:expr for expr,reg in re.findall(r'store_bf16\(out \+ (.+), (c[0-3])\);',mma)}
    assert len(stores)==4
    return text,mma,simt,a,b,stores


def source_coordinate_proof():
    text,mma,simt,a,b,stores=fields()
    for bx in (0,1,127):
        for lane in range(32):
            group,tid=lane//4,lane%4
            env=dict(bx=bx,by=0,warp=0,group=group,tid=tid,ROWS_PER_CTA=64,K=1024,N=8192,k0=0)
            env['row0']=evaluate(assign(mma,'row0'),**env)
            env['col']=evaluate(assign(mma,'col'),**env)
            env['token']=evaluate(assign(mma,'token'),token_base=0,**env)
            # Independent NVIDIA PTX A/B element register-coordinate formula.
            for i in range(8):
                expected_row=bx*64+group+(8 if i in (2,3,6,7) else 0)
                expected_k=2*tid+(i%2)+(8 if i>=4 else 0)
                assert evaluate(a[i//2],**env)+i%2==expected_row*1024+expected_k
            for i in range(4):
                assert evaluate(b[i//2],**env)+i%2==group*1024+2*tid+i%2+(8 if i>=2 else 0)
            for i in range(4):
                out_token=2*tid
                actual=evaluate(stores['c'+str(i)],out_token=out_token,**env)
                golden=(2*tid+i%2)*8192+bx*64+group+(8 if i>=2 else 0)
                assert actual==golden
    # Unique complete output coverage at adjacent m, including m=9 token tail.
    for m in (1,2,7,8,9):
        got=[]
        for by in range((m+7)//8):
            for warp in range(4):
                for lane in range(32):
                    env=dict(bx=0,by=by,warp=warp,group=lane//4,tid=lane%4,ROWS_PER_CTA=64,N=8192)
                    env['row0']=evaluate(assign(mma,'row0'),**env)
                    env['out_token']=evaluate(assign(mma,'out_token'),token_base=by*8,**env)
                    for reg,expr in stores.items():
                        offset=evaluate(expr,**env)
                        if offset//8192<m:got.append(offset)
        assert len(got)==len(set(got))==m*64
        assert set(got)=={t*8192+n for t in range(m) for n in range(64)}
    # Full SIMT row coverage and per-lane vector partition of K, from source.
    rows={evaluate(assign(simt,'row'),bx=bx,warp=w,r=r,ROWS_PER_CTA=64)
          for bx in range(128) for w in range(8) for r in range(8)}
    assert rows==set(range(8192))
    cols=[evaluate(assign(simt,'col'),k0=k0,lane=lane)+j
          for k0 in range(0,1024,256) for lane in range(32) for j in range(8)]
    assert len(cols)==len(set(cols))==1024 and set(cols)==set(range(1024))
    assert all((c*2)%16==0 for c in cols[::8])
    # Source ABI topology has no global partial/counter/second kernel call.
    for token in ('atomicAdd(', '__syncthreads(', 'cp.async', 'mbarrier.', 'wgmma.', 'tma_load'):
        assert token not in text
    return {'output_rows':8192,'k_columns_once_per_SIMT_row':1024,
            'mma_register_elements_checked':3*32*(8+4+4),'adjacent_m':[1,2,7,8,9],
            'scope':'actual source expressions vs independent PTX/dense coordinates, not compiled CUDA'}


def bits(v):return struct.unpack('<I',struct.pack('<f',v))[0]>>16
def value(v):return struct.unpack('<f',struct.pack('<I',v<<16))[0]


def numeric_address_interpretation():
    _,mma,simt,a,b,_=fields()
    # 16x1024 is a small ordinary Python fixture; exact integer arithmetic below
    # intentionally avoids pretending Python models GPU rounding/denormals.
    w=[[((r*7+k*3)%17)-8 for k in range(1024)] for r in range(16)]
    flat=[bits(float(v)) for row in w for v in row]
    cases={}
    for k in (0,15,16,63,64,1023):
        x=[0]*1024;x[k]=8;cases['onehot_'+str(k)]=x
    cases['cancellation']=[1 if k%2 else -1 for k in range(1024)]
    cases['sparse_outlier']=[32 if k%101==0 else (-1 if k%7==0 else 0) for k in range(1024)]
    for label,x in cases.items():
        xbits=[bits(float(v)) for v in x]
        dense=[sum(wr[k]*x[k] for k in range(1024)) for wr in w]
        # Reconstruct MMA tile operands using ACTUAL load offsets; place the
        # registers by the independent documented PTX coordinates, then dot.
        mma_sum=[0]*16
        for k0 in range(0,1024,16):
            aa={};bb={}
            for lane in range(32):
                g,t=lane//4,lane%4
                env=dict(row0=g,col=k0+2*t,token=g,K=1024)
                for i in range(8):
                    row=g+(8 if i in (2,3,6,7) else 0)
                    k=2*t+i%2+(8 if i>=4 else 0)
                    aa[row,k]=int(value(flat[evaluate(a[i//2],**env)+i%2]))
                for i in range(4):
                    k=2*t+i%2+(8 if i>=2 else 0)
                    bb[k,g]=int(value(xbits[evaluate(b[i//2],**env)+i%2])) if g==0 else 0
            for row in range(16):mma_sum[row]+=sum(aa[row,k]*bb[k,0] for k in range(16))
        # SIMT lanes' actual contiguous vector K coordinates and row ownership.
        simt_sum=[]
        for row in range(16):
            lanes=[]
            for lane in range(32):
                total=0
                for k0 in range(0,1024,256):
                    col=evaluate(assign(simt,'col'),lane=lane,k0=k0)
                    for j in range(8):total+=w[row][col+j]*x[col+j]
                lanes.append(total)
            for delta in (16,8,4,2,1):
                before=lanes[:]
                for lane in range(32-delta):lanes[lane]+=before[lane+delta]
            simt_sum.append(lanes[0])
        assert mma_sum==simt_sum==dense,label
    # Bit expansion/packing checks include signs, subnormals, extrema and NaNs;
    # no assertion about GPU arithmetic on exceptional values follows.
    patterns=[0,1,0x007f,0x0080,0x3f80,0x7f7f,0x7f80,0x7fc1,0x8000,0x8001,0xff7f,0xff80,0xffff]
    for lo in patterns:
        for hi in patterns:
            word=lo|(hi<<16)
            assert ((word&65535)<<16)==lo<<16 and ((word>>16)<<16)==hi<<16
    return {'dense_source_schedule_cases':list(cases),'represented_rows_per_case':16,
            'k':1024,'bf16_pair_patterns':len(patterns)**2,
            'scope':'small exact-integer address interpretation, not GPU accuracy'}


@dataclass(frozen=True)
class Tensor:
    info: plan.TensorInfo


class FakeBackend:
    def __init__(self):
        self.ctx=(7001,0,0xcafe);self.next=0x4000000;self.launches=[]
        self.bad_source=False;self.wrong_target=False;self.fail_launch=False
    def source_bundle_sha256(self):return 'wrong' if self.bad_source else plan.source_bundle()
    def context(self):return self.ctx
    def meta(self,t):return t.info
    def clone_weight(self,t):
        address=self.next;self.next+=0x2000000
        return Tensor(replace(t.info,address=address))
    def empty_output(self,m,n):
        self.next+=0x100000;return Tensor(plan.TensorInfo((m,n),(n,1),'bf16','cuda:0',self.next))
    def inspect(self,mode,m):
        return dict(plan.target(mode,m),kernel_pointer=0x9000+mode,cuda_context=self.ctx[2],
                    binary_version=0,ptx_version=0,num_regs=0,local_bytes=0)
    def finish_prepare(self):self.prepare_finished=True
    def launch(self,mode,m,w,x,out,ctx,expected):
        actual=self.inspect(mode,m)
        if self.wrong_target:actual['kernel_pointer']+=1
        if actual['kernel_pointer']!=expected:raise plan.Invalid('native_prelaunch_pointer_mismatch')
        if self.fail_launch:raise plan.Invalid('injected_native_launch_error')
        self.launches.append((mode,m));return actual


def data(m=1,**change):
    t=Tensor(plan.TensorInfo((m,1024),(1024,1),'bf16','cuda:0',0x20000000))
    d={'x':t,'config':{'layer':'o','m':m,'n':8192,'k':1024}};d.update(change);return d


def dispatch_checks():
    rows=[]
    def record(label,call,invalid=False):
        try:call()
        except plan.Invalid as e:
            assert invalid,(label,str(e));rows.append({'case':label,'verdict':'INVALID','code':str(e)})
        else:
            assert not invalid,label;rows.append({'case':label,'verdict':'VALID'})
    weight=Tensor(plan.TensorInfo((8192,1024),(1024,1),'bf16','cuda:0',0x100000))
    states={}
    for arm in ('A0','B0','AA0'):
        backend=FakeBackend();st=plan.prepare_o(backend,weight,arm);states[arm]=st
        assert backend.prepare_finished
        record(arm+'_primary',lambda st=st:plan.require_primary(data(),st))
        record(arm+'_actual_dispatch',lambda st=st:plan.kernel_fn(data(),st))
    b=states['B0'];assert b.backend.launches==[(1,1)]
    for m in (2,7,8,9):
        r=plan.resolved_plan(data(m),b);assert r['fallback'] and r['mode']==0
        record('adjacent_'+str(m)+'_control_dispatch',lambda m=m:plan.kernel_fn(data(m),b))
        record('adjacent_'+str(m)+'_not_primary',lambda m=m:plan.require_primary(data(m),b),True)
    disabled=plan.prepare_o(FakeBackend(),weight,'B0',enable_simt=False)
    record('disabled_switch_control_dispatch',lambda:plan.kernel_fn(data(),disabled))
    record('disabled_switch_no_false_primary',lambda:plan.require_primary(data(),disabled),True)
    misaligned=data();misaligned['x']=Tensor(replace(misaligned['x'].info,address=0x20000002))
    record('unaligned_x_control_dispatch',lambda:plan.kernel_fn(misaligned,b))
    record('unaligned_x_no_false_primary',lambda:plan.require_primary(misaligned,b),True)
    bad=data();bad['config']['n']=1024
    record('o_is_not_sliced_unpooler',lambda:plan.kernel_fn(bad,b),True)
    for m in (0,10,33):record('unsupported_m_'+str(m),lambda m=m:plan.kernel_fn(data(m),b),True)
    for key,val in [('strides',(1025,1)),('dtype','fp32'),('device','cuda:1')]:
        d=data();d['x']=Tensor(replace(d['x'].info,**{key:val}))
        record('bad_input_'+key,lambda d=d:plan.kernel_fn(d,b),True)
    d=data();d['x']=Tensor(replace(d['x'].info,address=b.output_info[1].address))
    record('input_output_overlap',lambda:plan.kernel_fn(d,b),True)
    missing=replace(b,descriptors=MappingProxyType({}))
    record('missing_plan',lambda:plan.kernel_fn(data(),missing),True)
    changed=replace(b,weight=Tensor(replace(b.weight_info,address=b.weight_info.address+16)))
    record('changed_weight_storage',lambda:plan.kernel_fn(data(),changed),True)
    prior=b.backend.ctx;b.backend.ctx=(7002,0,0xcafe)
    record('fork_pid_is_not_new_ownership',lambda:plan.kernel_fn(data(),b),True);b.backend.ctx=prior
    b.backend.ctx=(7001,0,0xbeef)
    record('changed_context',lambda:plan.kernel_fn(data(),b),True);b.backend.ctx=prior
    prior_count=len(b.backend.launches);b.backend.wrong_target=True
    record('wrong_native_target_prelaunch',lambda:plan.kernel_fn(data(),b),True)
    assert len(b.backend.launches)==prior_count;b.backend.wrong_target=False
    b.backend.fail_launch=True
    record('native_launch_error_no_fallback',lambda:plan.kernel_fn(data(),b),True);b.backend.fail_launch=False
    wrong=FakeBackend();wrong.bad_source=True
    record('extension_source_stamp_mismatch',lambda:plan.prepare_o(wrong,weight,'B0'),True)
    alias=FakeBackend();alias.clone_weight=lambda t:t
    record('weight_clone_alias',lambda:plan.prepare_o(alias,weight,'B0'),True)
    assert states['A0'].plan_ids[(0,1)]==states['AA0'].plan_ids[(0,1)]
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,default=HERE)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    for name in ('plan.py','torch_backend.py','source_packet.py'):
        ast.parse((HERE/name).read_text())
    result={'status':'SOURCE_STDLIB_PASS_ONLY','coordinates':source_coordinate_proof(),
            'representation':numeric_address_interpretation(),'dispatch':dispatch_checks(),
            'binding':bindings(),'compiler_calls':0,'gpu_calls':0,'torch_imported':False,
            'CUDA_syntax_or_accuracy_qualified':False,'h200_qualification':False}
    assert 'torch' not in sys.modules and 'triton' not in sys.modules
    (a.output_dir/'CPU_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'dispatch_cases':len(result['dispatch']),
                      'compiler_calls':0,'gpu_calls':0,'h200_qualification':False}))


if __name__=='__main__':main()
