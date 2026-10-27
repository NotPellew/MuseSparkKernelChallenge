import triton, triton.language as tl, torch
from triton.language.extra.cuda import gdc_wait, gdc_launch_dependents
@triton.jit
def k(x):
    gdc_wait()
    tl.store(x+tl.program_id(0), 1.0)
    gdc_launch_dependents()
x=torch.zeros(4,device='cuda')
k[(1,)](x, launch_pdl=True, num_warps=1)
torch.cuda.synchronize(); print('pdl ok', x)
g=torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    for _ in range(4): k[(1,)](x, launch_pdl=True, num_warps=1)
g.replay(); torch.cuda.synchronize(); print('pdl graph ok')
from cuda.bindings import runtime as rt
err,=rt.cudaMemsetAsync(x.data_ptr(),0,16,torch.cuda.current_stream().cuda_stream); torch.cuda.synchronize(); print(err, x)
