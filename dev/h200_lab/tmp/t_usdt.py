import os, torch
from torch.profiler import profile, ProfilerActivity
x=torch.ones(10,device='cuda')
with profile(activities=[ProfilerActivity.CUDA]) as p:
    x.add_(1); torch.cuda.synchronize()
print("done")
