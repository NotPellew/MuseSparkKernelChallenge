"""Compile-only adapter for dev/tools/preflight.py: cand_sow8_ns5.py with every SOW scale regime exposed as the
preflight's tiny / tiny2 / mid build slots, and the natural SC6W+PRMT WGS main build. NEVER submit."""
from pathlib import Path
import importlib.util
p = Path(__file__).with_name('cand_sow8_ns5.py')
spec = importlib.util.spec_from_file_location('sow8_ns5_compile', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_ext = m._ext
TINY_DEFINES = tuple(m.SOW_DEFINES) + ('-DOKC_PRMTSC=1', '-DOKC_SC6W=1')   # judge weights: SC6 + PRMT
TINY2_DEFINES = tuple(m.SOW_DEFINES) + ('-DOKC_PRMTSC=1',)                 # plain PRMT bytes
MID_DEFINES = tuple(m.SOW_DEFINES)                                         # generic exact LUT


def prepare(weights):
    return m.prepare(weights)


def kernel_fn(data, state):
    return m.kernel_fn(data, state)


def _main_defines(sfx):
    return tuple(m.MAIN_DEFINES) + ('-DOKC_SC6W=1',) + (() if sfx else ('-DOKC_PRMTSC=1',))
