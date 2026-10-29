# Is every e2m1 code x e4m3 block scale product exactly representable in bf16 (and fp16)?
import torch
codes = torch.tensor([0,0.5,1,1.5,2,3,4,6], dtype=torch.float64); codes = torch.cat([codes, -codes])
e4 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).double()
e4 = e4[torch.isfinite(e4)]
p = (codes[:,None]*e4[None,:]).flatten()
for dt in (torch.bfloat16, torch.float16):
    bad = (p.to(dt).double() != p).sum().item()
    print(dt, "products", p.numel(), "inexact", bad, "range", p.abs()[p!=0].min().item(), p.abs().max().item())
