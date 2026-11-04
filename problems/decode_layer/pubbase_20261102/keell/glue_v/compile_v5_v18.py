"""Compile-only adapter for dev/tools/preflight.py: builds ONLY V5's two v18 modules of keell/cand_keell_p3_sow6_v5.py
through that file's own builders (tt_v14_qkv_build_qkv with the pruned config list -> moe_tiny slot; build_olayer with
NP5_OLAYER_CFG -> moe_tiny2 slot). NEVER submit."""
from pathlib import Path
import importlib.util
p = Path(__file__).resolve().parents[1] / 'cand_keell_p3_sow6_v5.py'
spec = importlib.util.spec_from_file_location('cand_keell_p3_sow6_v5_pf', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
MOE_TINY_DEFINES = ('@qkvbig',)
MOE_TINY2_DEFINES = ('@olayer',)


def _moe_build(defines):
    if defines[0] == '@qkvbig':
        return m.tt_v14_qkv_build_qkv(m.tt_v14_qkv_EXPERIMENT_CONFIGS)
    if defines[0] == '@olayer':
        return m.build_olayer([m.NP5_OLAYER_CFG])
    raise ValueError(defines)


def prepare(weights):
    return m.prepare(weights)


def kernel_fn(data, state):
    return m.kernel_fn(data, state)
