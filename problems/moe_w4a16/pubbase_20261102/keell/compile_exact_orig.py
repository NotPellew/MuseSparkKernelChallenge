"""Compile-only adapter: cover real PRMT/SC6/bs8 builds missed by generic preflight. NEVER submit."""
from pathlib import Path
import importlib.util
p = Path(__file__).with_name('cand_keell_orig.py')
spec = importlib.util.spec_from_file_location('keell_compile_orig', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_ext = m._ext

def prepare(weights):
    return m.prepare(weights)

def kernel_fn(data, state):
    return m.kernel_fn(data, state)
TINY_DEFINES = tuple(m.TINY_DEFINES) + ('-DOKC_PRMTSC=1',)
TINY2_DEFINES = tuple(m.TINY2_DEFINES) + ('-DOKC_PRMTSC=1',)
MID_DEFINES = tuple(m.MID_DEFINES) + ('-DOKC_PRMTSC=1',)

def _main_defines(sfx):
    if sfx:
        return tuple(m.MAIN_DEFINES) + ('-DOKC_SC6W=1',)
    return m._ps_defs(8, {'sfx': ('-DOKC_PRMTSC=1',), 'sfxm': ('-DOKC_PRMTSC=1','-DOKC_SC6W=1'), 'sfxs': ('-DOKC_PRMTSC=1',)})
