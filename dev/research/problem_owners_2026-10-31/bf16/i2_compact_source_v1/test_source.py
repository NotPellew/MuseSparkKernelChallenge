# SPDX-License-Identifier: Apache-2.0
"""New compact-metadata/native-source checks; no old codec suite or torch."""
import argparse
import ast
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from types import MappingProxyType,SimpleNamespace
import adapter
from emit import generate,HELPER
from pinned import packer_source
from sidecar import SENTINEL,from_groups,from_fixed,validate_compact,sizes,Invalid

HERE=Path(__file__).resolve().parent


def d(seq,lane=0,reg=0,half=0,xor=1):return(seq<<18)|(lane<<13)|(reg<<8)|(half<<7)|xor


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,default=HERE)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True);rows=[]
    def test(name,call,invalid=None):
        try:call()
        except Invalid as e:
            assert invalid==str(e),(name,invalid,str(e));rows.append({'case':name,'verdict':'INVALID','code':str(e)})
        else:
            assert invalid is None,(name,'unexpected accept');rows.append({'case':name,'verdict':'VALID'})

    # Actual new host parser plus independently sliced original lists. Entry
    # order and every uint32 descriptor are preserved, including signed int32.
    for count in (0,1,31,32):
        entries=[d(i//32,i%32,reg=i%16,half=i%2,xor=1+i%127) for i in range(count)]
        groups=[[],entries,[d(1,31,15,1,127)]]
        fixed=[g+[SENTINEL]*(32-len(g)) for g in groups]
        compact=from_fixed(fixed);assert validate_compact(compact['words'],3)==groups
        test('fixed_compact_'+str(count),lambda fixed=fixed:from_fixed(fixed))
        # Interpret the emitted CUDA address expressions, not a copied GPU
        # arithmetic model; compare with independently indexed fixed rows.
        compact_address=re.search(r'return lane < count \? v18s_lde\(esc \+ (.+)\) :',HELPER).group(1)
        fixed_address=re.search(r'return v18s_lde\(esc \+ \(uint64_t\)(.+)\);',HELPER).group(1)
        for gw in range(3):
            begin,end=compact['words'][gw:gw+2];base=4
            for lane in range(32):
                got=compact['words'][eval(compact_address,{'__builtins__':{}},dict(base=base,begin=begin,lane=lane))] if lane<end-begin else SENTINEL
                fi=eval(fixed_address,{'__builtins__':{}},dict(gw=gw,lane=lane))
                expected=[v for row in fixed for v in row][fi]
                assert got==expected
    overflow=[d(0,i) for i in range(32)]+[d(1,0)]
    result=from_groups([overflow]);assert result['selected']=='raw_bf16_general_fallback' and not result['primary_valid']
    rows.append({'case':'33_escapes_raw_fallback_no_truncation','verdict':'VALID_RAW_FALLBACK'})
    signed=d(8192,31,15,1,127);sp=from_groups([[signed-(1<<32)]],8193)
    assert validate_compact(sp['words'],1,8193)==[[signed]]
    rows.append({'case':'signed_int32_descriptor_bits_preserved_general_parser','verdict':'VALID'})
    for g in (1,3,4096):
        for e in (0,g,32*g):
            s=sizes(g,e);assert s['compact_stored_bytes']==4*(g+1+e)
            assert s['compact_requested_metadata_bytes']==8*g+4*e
    rows.append({'case':'storage_vs_requested_byte_formula','verdict':'VALID'})

    valid=from_groups([[d(0),d(1,1)],[d(0,2)]])['words']
    def mutation(index,value):
        data=list(valid);data[index]=value;return lambda:validate_compact(data,2)
    test('nonzero_first_offset',mutation(0,1),'compact_head_tail')
    test('wrong_terminal_offset',mutation(2,2),'compact_head_tail')
    test('decreasing_offset',mutation(1,4),'compact_bounds_or_capacity')
    test('truncated_offsets',lambda:validate_compact([0,0],2),'compact_length')
    test('zero_groups',lambda:validate_compact([0],0),'group_count')
    test('descriptor_bad_sequence',mutation(3,d(2)),'descriptor_sequence')
    test('descriptor_bad_register',mutation(3,d(0,0,16)),'descriptor_register')
    test('descriptor_zero_XOR',mutation(3,d(0,0,0,0,0)),'zero_XOR')
    test('sentinel_inside_payload',mutation(3,SENTINEL),'sentinel_not_descriptor')
    test('descending_sequence',lambda:from_groups([[d(1),d(0)]]),'descriptor_order')
    test('duplicate_patch',lambda:from_groups([[d(0),d(0,xor=2)]]),'duplicate_patch_coordinate')
    test('fixed_sentinel_hole',lambda:from_fixed([[SENTINEL,d(0)]+[SENTINEL]*30]),'fixed_sentinel_hole')
    test('fixed_row33',lambda:from_fixed([[SENTINEL]*33]),'fixed_row_capacity')
    test('bool_descriptor',lambda:from_groups([[True]]),'uint32_or_int32')
    test('int_overflow_descriptor',lambda:from_groups([[1<<32]]),'uint32_or_int32')
    test('uint_offset_overflow',mutation(1,1<<32),'uint32_or_int32')

    # Source-only proof: reverse ONLY enumerated metadata/ABI substitutions to
    # the exact original retained source. Decoder/MMA/reduction/output bytes
    # are unchanged. Three native exports, including real FMT0 fallback.
    code,proof=generate();assert proof['reverse_bytes_equal']
    assert proof['unchanged_body_reverse_sha256']==proof['original_kept_body_sha256']
    assert all('i2_'+k+'_o8_launch' in code for k in ('fixed','compact','raw'))
    assert code.count('i2_escape_entry<ESC_COMPACT>')==2
    assert code.count('my_e = v18s_lde(esc + (size_t)gw * 32 + lane);')==0
    assert 'base + end > words' in code and 'end - begin > 32' in code
    ast.parse(packer_source())
    rows.append({'case':'exact_original_math_body_and_exports','verdict':'VALID','cuda_sha256':proof['cuda_sha256']})

    # Exercise ACTUAL Python launch boundary/ABI using metadata-only stand-ins.
    class T:
        def __init__(self,shape,dtype,pointer):self.shape=shape;self.dtype=dtype;self.pointer=pointer;self.device='cuda:0';self.is_cuda=True
        def data_ptr(self):return self.pointer
        def is_contiguous(self):return True
        def numel(self):
            n=1
            for v in self.shape:n*=v
            return n
        def element_size(self):return 1 if self.dtype=='u8' else 2 if self.dtype=='bf16' else 4
    cuda=SimpleNamespace(current_device=lambda:0,current_stream=lambda *args:SimpleNamespace(cuda_stream=999))
    torch=SimpleNamespace(cuda=cuda,bfloat16='bf16',int32='i32')
    calls=[];native=SimpleNamespace(context_key=lambda:42,launch=lambda *args:calls.append(args) or 0)
    wp=T((1536,),'u8',0x100000);meta=T((4,),'i32',0x200000);out=T((8,8192),'bf16',0x300000)
    receipt={'requested':'compact','primary_valid':True,'payload_bytes':1536}
    state=adapter.Prepared(torch,native,wp,meta,out,1,4,7,0,(os.getpid(),0,42),
        (wp.data_ptr(),meta.data_ptr(),out.data_ptr()),MappingProxyType(receipt))
    x=T((8,1024),'bf16',0x400000);data={'x':x,'config':{'layer':'o','m':8,'n':8192,'k':1024}}
    assert adapter.kernel_fn(data,state) is out
    assert calls[-1]==(1,0x100000,0x400000,0x300000,0x200000,4,7,0,999,42,0)
    rows.append({'case':'actual_adapter_native_ABI_forwarding','verdict':'VALID','metadata_fixture_only':True})
    test('wrong_primary_mode_label',lambda:adapter.require_primary(replace(state,mode=0)),'wrong_primary_path')
    test('raw_fallback_not_primary',lambda:adapter.require_primary(replace(state,mode=2)),'wrong_primary_path')
    test('sidecar_extent_changed',lambda:adapter.kernel_fn(data,replace(state,words=3)),'sidecar_extent_dtype')
    test('wrong_context',lambda:adapter.kernel_fn(data,replace(state,context=(os.getpid(),0,43))),'process_device_context')
    bad={'x':T((8,1024),'bf16',0x300000),'config':data['config']}
    test('input_output_overlap',lambda:adapter.kernel_fn(bad,state),'input_output_overlap')
    assert 'torch' not in sys.modules
    result={'status':'SOURCE_STDLIB_ONLY_PASS','cases':rows,'case_count':len(rows),
            'patch_proof':proof,'native_compiler_calls':0,'GPU_calls':0,'torch_imported':False,
            'native_CUDA_syntax_or_numeric_qualified':False,'h200_qualification':False}
    (a.output_dir/'CPU_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'case_count':len(rows),'native_compiler_calls':0,'GPU_calls':0}))


if __name__=='__main__':main()
