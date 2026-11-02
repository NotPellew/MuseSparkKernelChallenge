"""Compile-only adapter for the natural SC6 WGS build. NEVER submit."""
from pathlib import Path
import importlib.util
p = Path(__file__).with_name('cand_keell_p.py')
spec = importlib.util.spec_from_file_location('keell_compile_portable', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_ext = m._ext

def prepare(weights):
    return m.prepare(weights)

def kernel_fn(data, state):
    return m.kernel_fn(data, state)

def _main_defines(sfx):
    return tuple(m.MAIN_DEFINES) + ('-DOKC_SC6W=1',) + (() if sfx else ('-DOKC_PRMTSC=1',))
