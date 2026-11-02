"""Compile-only adapter for dev/tools/preflight.py: builds ONLY the SOW v2 + route-mode (L2) module of keell/cand_keell_p3_sow3.py (regime
SC6 + PRMT), through that file's own _sow_ext, in the preflight's moe_tiny slot. NEVER submit."""
from pathlib import Path
import importlib.util
p = Path(__file__).with_name('cand_keell_p3_sow3.py')
spec = importlib.util.spec_from_file_location('cand_keell_p3_sow3_pf', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
MOE_TINY_DEFINES = ('@sowpf',) + ('-DOKC_PRMTSC=1', '-DOKC_SC6W=1')


def _moe_build(defines):
    assert defines and defines[0] == '@sowpf'
    return m._sow_ext(tuple(defines[1:]))


def prepare(weights):
    return m.prepare(weights)


def kernel_fn(data, state):
    return m.kernel_fn(data, state)
