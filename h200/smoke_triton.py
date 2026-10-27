#!/usr/bin/env python3
"""P0 smoke: Triton JIT compiles and runs a kernel here (every candidate needs it)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _smoke(x_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(x_ptr + offs, tl.load(x_ptr + offs, mask=offs < n) + 1.0, mask=offs < n)


x = torch.zeros(4096, device="cuda")
_smoke[(4,)](x, x.numel(), BLOCK=1024)
torch.cuda.synchronize()
assert float(x.sum()) == 4096.0
print(f"METRIC triton_ok=1  (triton {triton.__version__}, torch {torch.__version__}, {torch.cuda.get_device_name()})")
