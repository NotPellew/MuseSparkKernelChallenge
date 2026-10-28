#!/usr/bin/env python3
"""Local sm_90a device-only compile of attn_kernel<8, true, 0> (the flat q_len 8 kernel) with lab flags:
registers, spills, ptxas warnings (C7515 wgmma serialization). Never launches anything. Local nvcc is 13.4,
not the judge's 13.0: register counts are indicative only.
usage: devcompile.py FILE OUTDIR [-DFLAG=..]..."""
import importlib.util, subprocess, sys
from pathlib import Path
f, out, flags = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
text = Path(f).read_text()
src = text.split('CUDA_SRC = r"""', 1)[1].split('"""', 1)[0]
src = src.split('template <int L>\nvoid launch(', 1)[0]
src = src.replace('#include <torch/extension.h>', '#include <cuda_runtime.h>').replace('#include <ATen/cuda/CUDAContext.h>', '')
ALL = '--all' in flags
flags = [x for x in flags if x != '--all']
inst = [(8, 'true', 0)]
if ALL:
    inst = [(L, 'false', m) for L in (1, 8) for m in (1, 2, 3, 5, 7, 9, 11, 13, 15)] + [(1, 'true', 0), (8, 'true', 0)]
src += '\nnamespace {\n' + ''.join(f'template __global__ void attn_kernel<{L}, {F}, {m}>(const __grid_constant__ Params p);\n' for L, F, m in inst) + '}\n'
out.mkdir(parents=True, exist_ok=True)
(out / 'device.cu').write_text(src)
r = subprocess.run(['nvcc', '-O3', '-arch=sm_90a', '-DOKC_SM90=1', '--expt-relaxed-constexpr', '--cubin', '-Xptxas=-v',
                    *flags, str(out / 'device.cu'), '-o', str(out / 'device.cubin')], capture_output=True, text=True)
txt = r.stdout + r.stderr
(out / 'ptxas.log').write_text(txt)
for line in txt.splitlines():
    if 'attn_kernel' in line or 'registers' in line or 'spill' in line or 'C75' in line or 'error' in line.lower() or 'warning' in line.lower():
        print(line)
sys.exit(r.returncode)
