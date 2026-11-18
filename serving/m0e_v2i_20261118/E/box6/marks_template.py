"""Diagnostic stream markers. install() generates twelve distinct CUPTI kernel names."""
from pathlib import Path


def install(path: Path):
    names = [(f"box6_begin_{i}", f"box6_end_{i}") for i in range(6)]
    source = """from contextlib import contextmanager
import torch
import triton
import triton.language as tl

_buffers = {}
"""
    for pair in names:
        for name in pair:
            source += f"\n@triton.jit\ndef {name}(ptr):\n    tl.store(ptr, 1)\n"
    source += "\n_pairs = [" + ",".join(f"({a},{b})" for a,b in names) + "]\n"
    source += """
@contextmanager
def mark(layer, stream):
    device = stream.device
    if device not in _buffers:
        _buffers[device] = torch.empty(1, dtype=torch.int32, device=device)
    buf = _buffers[device]
    begin, end = _pairs[layer]
    begin[(1,)](buf, num_warps=1)
    try:
        yield
    finally:
        end[(1,)](buf, num_warps=1)
"""
    compile(source, str(path), "exec")
    path.write_text(source)

