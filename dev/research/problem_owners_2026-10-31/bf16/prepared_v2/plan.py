# SPDX-License-Identifier: Apache-2.0
"""Actual tiny-o prepare/dispatch boundary; importing this module is stdlib-only.

No compilation, tensor library import, kernel selection from values, or evidence
I/O occurs inside kernel_fn. The caller supplies an already built backend.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType

HERE = Path(__file__).resolve().parent
SOURCE_FILES = ('tiny_o_abi.h','tiny_o.cu','binding.cpp','plan.py','torch_backend.py')
N, K = 8192, 1024
LAYOUT = {'format':'bf16_raw','order':'row_major','n':N,'k':K,
          'row_stride_elements':K,'element_bytes':2,'lossless_repack':'identity'}
LAYOUT_SHA256 = sha256(json.dumps(LAYOUT,sort_keys=True,separators=(',',':')).encode()).hexdigest()


class Invalid(RuntimeError):
    pass


def need(value, reason):
    if not value:
        raise Invalid(reason)


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def source_bundle():
    """Source stamp, not a loaded-image hash. Called only outside timed code."""
    return digest({name:sha256((HERE/name).read_bytes()).hexdigest() for name in SOURCE_FILES})


@dataclass(frozen=True)
class TensorInfo:
    shape: tuple
    strides: tuple
    dtype: str
    device: str
    address: int


def dense(info, shape, device=None, alignment=2):
    need(type(info) is TensorInfo and info.dtype=='bf16' and info.shape==shape,
         'tensor_shape_or_dtype')
    need(info.strides==(shape[1],1) and type(info.address) is int
         and info.address>0 and info.address%alignment==0, 'tensor_stride_or_alignment')
    if device is not None:
        need(info.device==device,'tensor_device')


def target(mode, m):
    need(type(mode) is int and mode in (0,1) and type(m) is int and 1<=m<=9
         and (mode==0 or m==1),'unsupported_shape_or_mode')
    return {'mode':mode,'m':m,'symbol':'bf16_tiny_o_simt_raw' if mode else 'bf16_tiny_o_mma_raw',
            'grid':(128,1 if mode else (m+7)//8,1),
            'block':(256 if mode else 128,1,1),'smem_bytes':0}


def plan_id(source_sha, mode, m):
    return digest({'source_bundle_sha256':source_sha,'target':target(mode,m),
                   'layout_sha256':LAYOUT_SHA256,'layer':'o','m':m,'n':N,'k':K,
                   'output_slice':[0,N],'split_k':1,'acc':'fp32','out':'bf16',
                   'mutable_global_scratch_bytes':0,'ownership':'fresh_process_serialized'})


def check_descriptor(d, mode, m):
    need(type(d) is dict,'descriptor_type')
    for key,value in target(mode,m).items():
        need(d.get(key)==value and type(d.get(key)) is type(value),'native_'+key)
    need(type(d.get('kernel_pointer')) is int and d['kernel_pointer']>0,'native_kernel_pointer')


@dataclass(frozen=True)
class Prepared:
    backend: object
    weight: object
    weight_info: TensorInfo
    outputs: object
    output_info: object
    descriptors: object
    plan_ids: object
    context: tuple
    source_sha: str
    arm: str
    enable_simt: bool


def prepare_o(backend, weight, arm, *, enable_simt=True):
    """Compile-free prepare with private W/output allocations and no global scratch.

    The backend must already exist; it may not lazily build in inspect/launch.
    Only m=1..9 is prepared. Other workloads are outside this diagnostic packet.
    """
    need(arm in ('A0','B0','AA0') and type(enable_simt) is bool,'arm_or_switch')
    source_sha=source_bundle()
    need(backend.source_bundle_sha256()==source_sha,'extension_source_stamp')
    original=backend.meta(weight);dense(original,(N,K),alignment=2)
    owned=backend.clone_weight(weight);wi=backend.meta(owned)
    dense(wi,(N,K),original.device,16)
    need(wi.address!=original.address,'weight_clone_not_private')
    context=tuple(backend.context())
    need(len(context)==3 and all(type(v) is int for v in context) and all(v>0 for v in (context[0],context[2])),'context_key')
    outputs={m:backend.empty_output(m,N) for m in range(1,10)}
    infos={m:backend.meta(t) for m,t in outputs.items()}
    for m,info in infos.items():dense(info,(m,N),wi.device,2)
    # The output is the only mutable global storage. No aliases across outputs/W.
    intervals=[(wi.address,wi.address+N*K*2)]
    for m,info in infos.items():
        end=info.address+m*N*2
        need(all(end<=lo or info.address>=hi for lo,hi in intervals),'owned_storage_overlap')
        intervals.append((info.address,end))
    descriptors={};ids={}
    for mode,m in [(0,m) for m in range(1,10)]+([(1,1)] if arm=='B0' and enable_simt else []):
        d=dict(backend.inspect(mode,m));check_descriptor(d,mode,m)
        need(d.get('cuda_context')==context[2],'inspect_context')
        descriptors[(mode,m)]=MappingProxyType(d);ids[(mode,m)]=plan_id(source_sha,mode,m)
    # Finish the private asynchronous weight copy before returning prepare.
    # This untimed synchronization is never in kernel_fn/captured work.
    backend.finish_prepare()
    need(tuple(backend.context())==context,'prepare_context_changed')
    return Prepared(backend,owned,wi,MappingProxyType(outputs),MappingProxyType(infos),
                    MappingProxyType(descriptors),MappingProxyType(ids),context,source_sha,arm,enable_simt)


def selection(data,state):
    need(type(data) is dict and set(data)=={'x','config'},'data_schema')
    c=data['config'];need(type(c) is dict and set(c)=={'layer','m','n','k'},'config_schema')
    m=c['m'];need(type(m) is int and 1<=m<=9 and c['layer']=='o'
                 and type(c['n']) is int and c['n']==N and type(c['k']) is int and c['k']==K,
                 'unsupported_shape')
    need(tuple(state.backend.context())==state.context,'wrong_process_device_or_context')
    xi=state.backend.meta(data['x']);dense(xi,(m,K),state.weight_info.device,2)
    mode=int(state.arm=='B0' and state.enable_simt and m==1 and xi.address%16==0)
    reason=None if mode else ('control_arm' if state.arm!='B0' else
             'prepare_simt_disabled' if not state.enable_simt else
             'adjacent_m_uses_control' if m!=1 else 'unaligned_x_uses_control')
    wi=state.backend.meta(state.weight);oi=state.backend.meta(state.outputs[m])
    need(wi==state.weight_info and oi==state.output_info[m],'prepared_storage_changed')
    # out has __restrict__ ownership and must not alias the current x input.
    need(oi.address+m*N*2<=xi.address or xi.address+m*K*2<=oi.address,'output_input_overlap')
    d=state.descriptors.get((mode,m));need(d is not None,'missing_prepared_plan')
    check_descriptor(dict(d),mode,m)
    return mode,m,reason,d


def resolved_plan(data,state):
    mode,m,reason,d=selection(data,state)
    return {'arm':state.arm,'mode':mode,'m':m,'plan_sha256':state.plan_ids[(mode,m)],
            'symbol':d['symbol'],'geometry':{k:d[k] for k in ('grid','block','smem_bytes')},
            'layout_sha256':LAYOUT_SHA256,'format':'bf16_raw','fallback':bool(reason and state.arm=='B0'),
            'fallback_reason':reason,'global_scratch_bytes':0,'context':state.context,
            'output_address':state.output_info[m].address,'loaded_image_sha256':None}


def require_primary(data,state):
    r=resolved_plan(data,state)
    need(r['m']==1 and not r['fallback'],'performance_arm_not_primary')
    return r


def kernel_fn(data,state):
    """No allocation/JIT/I/O; the chosen native launch writes the entire output."""
    mode,m,_,expected=selection(data,state)
    actual=state.backend.launch(mode,m,state.weight,data['x'],state.outputs[m],state.context[2],expected['kernel_pointer'])
    check_descriptor(actual,mode,m)
    need(actual['kernel_pointer']==expected['kernel_pointer'],'native_launch_target_changed')
    return state.outputs[m]
