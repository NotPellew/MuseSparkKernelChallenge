# SPDX-License-Identifier: Apache-2.0
"""Actual future prepare/launch adapter. Stdlib imports only; never compiles.

Original MIT packer functions are extracted from exact immutable source. They
execute ONLY when a caller explicitly supplies torch/weights/prebuilt native.
"""
from dataclasses import dataclass
import os
from types import MappingProxyType
from emit import generate
from pinned import packer_source
from sidecar import from_fixed,validate_compact,Invalid,need


@dataclass(frozen=True)
class Prepared:
    torch:object
    native:object
    wp:object
    esc:object
    output:object
    mode:int
    words:int
    t01:int
    u01:int
    context:tuple
    pointers:tuple
    receipt:object


def prepare(torch,native,w,kind,force_raw=False):
    need(kind in ('fixed','compact') and type(force_raw) is bool,'sidecar_kind_switch')
    need(tuple(w.shape)==(8192,1024) and w.dtype==torch.bfloat16 and w.is_cuda,'weight_shape_dtype')
    device=torch.cuda.current_device();need(w.device.index==device,'current_weight_device')
    _,proof=generate();need(native.generated_cuda_sha256()==proof['cuda_sha256'],'native_source_stamp')
    context=(os.getpid(),device,native.context_key())
    env={'torch':torch}
    exec(compile(packer_source(),'<pinned-original-MIT-packer>','exec'),env)
    units=env['v18s_pack_format'](w,0 if force_raw else 1)
    stream=env['v18s_stream'](units,1,1,8,2,1) if units is not None else None
    reason=None
    if stream is None:
        units=env['v18s_pack_format'](w,0);stream=env['v18s_stream'](units,1,1,8,2,1)
        reason='codec_or_escape_capacity_general_raw_fallback'
    need(stream is not None,'general_raw_stream_unavailable')
    if stream['fmt']==0:
        mode,metadata,words=2,None,0
        reason=reason or 'forced_raw_prepare_switch'
    else:
        fixed=stream['esc'].cpu().tolist()  # untimed weight metadata only
        compact=from_fixed(fixed)
        need(compact['primary_valid'] and compact['groups']==4096,'stream_metadata_contract')
        if kind=='fixed':mode,metadata,words=0,stream['esc'],4096*32
        else:
            values=compact['words'];validate_compact(values,4096)
            signed=[v if v<(1<<31) else v-(1<<32) for v in values]
            metadata=torch.tensor(signed,dtype=torch.int32,device=w.device)
            mode,words=1,len(signed)
    wp=stream['wp'];out=torch.empty((8,8192),dtype=torch.bfloat16,device=w.device)
    pointers=(wp.data_ptr(),0 if metadata is None else metadata.data_ptr(),out.data_ptr())
    # Original query1 initializes its per-instantiation shared-memory attributes
    # and queries occupancy WITHOUT launching. Do this in prepare, not capture.
    # The wp pointer is only a nonzero aligned placeholder for query's unused x.
    active=native.launch(mode,pointers[0],pointers[0],pointers[2],pointers[1],words,
        stream['t01'],stream['u01'],torch.cuda.current_stream(w.device).cuda_stream,context[2],1)
    need(active>0,'native_prepare_query_failed')
    torch.cuda.current_stream(w.device).synchronize()
    need(context==(os.getpid(),torch.cuda.current_device(),native.context_key()),'prepare_context_changed')
    receipt={'selected':('fixed','compact','raw_bf16_general_fallback')[mode],
             'requested':kind,'fallback':mode==2,'fallback_reason':reason,
             'format':0 if mode==2 else 1,'metadata_words':words,
             'payload_bytes':wp.numel()*wp.element_size(),'primary_valid':mode!=2,
             'generated_cuda_sha256':proof['cuda_sha256'],'driver_loaded_image_sha256':None,
             'prepare_active_blocks_per_SM':active,
             'geometry':{'grid':[512,1,1],'block':[256,1,1],'dynamic_smem_bytes':4096}}
    return Prepared(torch,native,wp,metadata,out,mode,words,stream['t01'],stream['u01'],context,pointers,MappingProxyType(receipt))


def kernel_fn(data,state):
    t=state.torch;x=data['x'];c=data['config']
    need(c=={'layer':'o','m':8,'n':8192,'k':1024} and tuple(x.shape)==(8,1024)
         and x.dtype==t.bfloat16 and x.is_cuda and x.is_contiguous() and x.data_ptr()%16==0,'input_contract')
    need((os.getpid(),t.cuda.current_device(),state.native.context_key())==state.context
         and x.device==state.wp.device,'process_device_context')
    pointers=(state.wp.data_ptr(),0 if state.esc is None else state.esc.data_ptr(),state.output.data_ptr())
    need(pointers==state.pointers,'prepared_storage_changed')
    need(state.wp.is_contiguous() and state.wp.numel()*state.wp.element_size()==state.receipt['payload_bytes'],
         'payload_extent_changed')
    need(tuple(state.output.shape)==(8,8192) and state.output.dtype==t.bfloat16
         and state.output.is_contiguous(),'output_shape_dtype')
    need((state.esc is None and state.mode==2 and state.words==0) or
         (state.esc is not None and state.esc.dtype==t.int32 and state.esc.is_contiguous()
          and state.esc.numel()==state.words),'sidecar_extent_dtype')
    need(x.data_ptr()+8*1024*2<=pointers[2] or pointers[2]+8*8192*2<=x.data_ptr(),'input_output_overlap')
    rc=state.native.launch(state.mode,pointers[0],x.data_ptr(),pointers[2],pointers[1],state.words,
        state.t01,state.u01,t.cuda.current_stream(x.device).cuda_stream,state.context[2],0)
    need(rc==0,'native_launch_error_no_fallback')
    return state.output


def require_primary(state):
    need(state.mode=={'fixed':0,'compact':1}.get(state.receipt['requested'])
         and state.receipt['primary_valid'],'wrong_primary_path')
    return dict(state.receipt)
