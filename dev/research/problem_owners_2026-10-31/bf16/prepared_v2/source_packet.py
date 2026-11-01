# SPDX-License-Identifier: Apache-2.0
"""Stdlib source binding generator/inspector. Has NO compiler or GPU path."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from plan import HERE, LAYOUT, LAYOUT_SHA256, SOURCE_FILES, plan_id, source_bundle, target

ROOT=HERE.parents[4]
PINS={
 'TASK.md':'deb9118fa75cbc03c2ebd16b283e72a0314168d40299fa7501373eb1960a2bc4',
 'reference.py':'e62491abc9ddcad33f5faba8b0ee74cf6370b7be5dd2dc05031742f3ebf7147d',
 'baseline.py':'39f52ea5b65505958aa9dee9c8129dd394cbba4e670046f862b5a88ce91a0574',
 'dev/r13_hybrid/cand_r13_hybrid_frozen.py':'bdeaa73951442ac6a8f69d8ff6821bb740664e5b6d8163b59131d1f5f24f438d',
}


def bindings():
    for name,expected in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('immutable input pin mismatch: '+name)
    code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in SOURCE_FILES}
    s=source_bundle()
    warps={r:target(mode,1)['grid'][0]*target(mode,1)['block'][0]//32
           for r,mode in [('A0',0),('B0',1)]}
    reads={r:{'weight_read':8192*1024*2,'input_read':1024*2*w,'output_write':8192*2,
              'scratch_read':0,'scratch_write':0} for r,w in warps.items()}
    totals={r:sum(parts.values()) for r,parts in reads.items()}
    return {'status':'REAL_SOURCE_BINDING_ONLY_H200_HOLD','source_bundle_sha256':s,
       'source_files_sha256':code,'immutable_inputs_sha256':PINS,'layout':LAYOUT,'layout_sha256':LAYOUT_SHA256,
       'shape':{'layer':'o','m':1,'n':8192,'k':1024,'split_k':1,'output_slice':[0,8192],
                'x_dtype':'bf16','weight_dtype':'bf16','acc_dtype':'fp32','out_dtype':'bf16'},
       'arms':{r:{'source_bundle_sha256':s,'plan_sha256':plan_id(s,int(r=='B0'),1),
           'target':target(int(r=='B0'),1),'format':'bf16_raw','layout_sha256':LAYOUT_SHA256,
           'mutable_global_scratch_bytes':0,'loaded_image_sha256':None,'payload_sha256':None}
           for r in ('A0','B0','AA0')},
       'aa_protocol':'fresh_process_same_code',
       'source_operation_counts':{
           'SIMT':{'fma_fp32':8192*1024,'shuffle_add_lane_operations':8192*32*5,'bf16_output_conversions':8192},
           'MMA':{'mma_m16n8k16_instructions':warps['A0']*1024//16,
                  'tensor_fma_slots':warps['A0']*(1024//16)*16*8*16,'bf16_output_conversions':8192}},
       'source_access_counts_m1':reads,'source_requested_total_bytes_m1':totals,
       'B_minus_A_requested_bytes':totals['B0']-totals['A0'],
       'unique_logical_total_bytes':8192*1024*2+1024*2+8192*2,
       'measured_time_moved_ns':None,'SIMT_compute_peak_flops_per_s':None,
       'byte_count_limit':'Source-level requested bytes before cache/coalescing/compiler; not measured HBM transactions. Unique logical input is only 2048 bytes; actual source rereads counted separately.',
       'unbound':['compiled/loaded binary identity','real weight/input payload and numerical checker results',
                  'actual graph/profile collectors and clock/cold-L2 data','full budget and release reviews'],
       'h200_qualification':False,'compiler_calls':0,'gpu_calls':0}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--emit-build-identity',action='store_true')
    p.add_argument('--write-bindings',type=Path)
    a=p.parse_args()
    if a.emit_build_identity:
        # Explicit stdlib source generation, not a build. Refuse stale overwrite.
        text='// Generated source stamp; NOT a loaded-image hash.\n#define TINY_O_SOURCE_SHA256 "'+source_bundle()+'"\n'
        dest=HERE/'build_identity.h'
        if dest.exists() and dest.read_text()!=text:raise SystemExit('stale identity header: create a new version before sealing')
        if not dest.exists():dest.write_text(text)
    value=bindings()
    if a.write_bindings:
        with a.write_bindings.open('x') as f:f.write(json.dumps(value,indent=2)+'\n')
    else:print(json.dumps(value,indent=2))


if __name__=='__main__':main()
