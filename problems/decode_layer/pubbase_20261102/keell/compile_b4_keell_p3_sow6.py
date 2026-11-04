"""Compile-only adapter for dev/tools/preflight.py: builds ONLY the WGS b4 MoE module (MOE_DEFINES + -DOKC_B4FIN=1,
regime SC6 + PRMT) of keell/cand_keell_p3_sow6.py through that file's own _ma_ext, in the preflight's moe_tiny slot.
C1 runs this build at 4 <= T <= 32; PT (OKC_WGSPT) triggers its dependents after the last weight issue. NEVER submit."""
from pathlib import Path
import importlib.util
p = Path(__file__).with_name('cand_keell_p3_sow6.py')
spec = importlib.util.spec_from_file_location('cand_keell_p3_sow6_b4ptpf', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
MOE_TINY_DEFINES = ('@b4pf',) + tuple(m.MOE_DEFINES) + ('-DOKC_B4FIN=1', '-DOKC_WGSPT=1', '-DOKC_PRMTSC=1', '-DOKC_SC6W=1')


def _moe_build(defines):
    assert defines and defines[0] == '@b4pf'
    return m._ma_ext(tuple(defines[1:]))


def prepare(weights):
    return m.prepare(weights)


def kernel_fn(data, state):
    return m.kernel_fn(data, state)
