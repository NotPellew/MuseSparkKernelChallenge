"""Compile-only adapter for dev/tools/preflight.py: builds the bfp-derived modules of cand_keell_p3_sow2.py that the standard
preflight does not reach (_de_ext: narrow QKV sk2; _gle_ext: o + fused pooler/router sk2), in the moe_tiny / moe_tiny2
slots. NEVER submit."""
from pathlib import Path
import importlib.util
p = Path(__file__).with_name('cand_keell_p3_sow2.py')
spec = importlib.util.spec_from_file_location('cand_keell_p3_sow2_dense_pf', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
MOE_TINY_DEFINES = ('@de',)
MOE_TINY2_DEFINES = ('@gle',)


def _moe_build(defines):
    return m._de_ext() if defines[0] == '@de' else m._gle_ext()


def prepare(weights):
    return m.prepare(weights)


def kernel_fn(data, state):
    return m.kernel_fn(data, state)
