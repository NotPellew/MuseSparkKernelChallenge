"""Compile-only adapter for dev/tools/preflight.py: builds ONLY the FP32 router module of keell/cand_keell_p3_sow6_v4b.py
(router_fp32_kernel + the V4 np_route_kernel), through that file's own _router_fp32_ext, in the preflight's moe_tiny
slot. NEVER submit."""
from pathlib import Path
import importlib.util
p = Path(__file__).resolve().parents[1] / 'cand_keell_p3_sow6_v4b.py'
spec = importlib.util.spec_from_file_location('cand_keell_p3_sow6_v4b_pf', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
MOE_TINY_DEFINES = ('@router',)


def _moe_build(defines):
    assert defines and defines[0] == '@router'
    return m._router_fp32_ext()


def prepare(weights):
    return m.prepare(weights)


def kernel_fn(data, state):
    return m.kernel_fn(data, state)
