#!/usr/bin/env python3
"""sm_90a compile only, never launches GPU kernels. Local CUDA is not the judge compiler."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
os.environ['TORCH_CUDA_ARCH_LIST']='9.0a'
os.environ.setdefault('MAX_JOBS','2')
import torch
import torch.utils.cpp_extension as ce
torch.cuda.get_device_capability=lambda *a,**k:(9,0)
p=argparse.ArgumentParser();p.add_argument('files',nargs='+');p.add_argument('--out',required=True);p.add_argument('--device-only',action='store_true');a=p.parse_args()
root=Path(a.out).resolve();root.mkdir(parents=True,exist_ok=True)
os.environ['TORCH_EXTENSIONS_DIR']=str(root/'ext')
orig=ce.load_inline

def load(*args,**kwargs):
    # Local GCC 15 rejects nvcc-translated torch dependent types unless this warning is disabled.
    kwargs['extra_cuda_cflags'] += ['-Xptxas','-v','-Xcompiler=-Wno-template-body']
    kwargs['verbose']=True
    return orig(*args,**kwargs)
ce.load_inline=load
for name in a.files:
    spec=importlib.util.spec_from_file_location('compile_candidate',name);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    if a.device_only:
        import subprocess
        source=m.CUDA_SRC.split('template <int L>\nvoid launch(',1)[0]
        source=source.replace('#include <torch/extension.h>','#include <cuda_runtime.h>').replace('#include <ATen/cuda/CUDAContext.h>','')
        inst='\nnamespace {\n'
        for L in (1,8):
            for mode in (1,2,3,5,7,9,11,13,15):
                inst+=f'template __global__ void attn_kernel<{L}, false, {mode}>(const __grid_constant__ Params p);\n'
            inst+=f'template __global__ void attn_kernel<{L}, true, 0>(const __grid_constant__ Params p);\n'
        source+=inst+'}\n'
        out=root/Path(name).stem;out.mkdir(exist_ok=True)
        (out/'device.cu').write_text(source)
        subprocess.run(['nvcc','-O3','-arch=sm_90a','-DOKC_SM90=1','--expt-relaxed-constexpr','--cubin','-Xptxas=-v',*getattr(m,'_LAB_FLAGS',()),str(out/'device.cu'),'-o',str(out/'device.cubin')],check=True)
    elif hasattr(m,'_sliding_module'):m._sliding_module()
    else:m._module()
    print('COMPILE_ONLY_OK',name,flush=True)
