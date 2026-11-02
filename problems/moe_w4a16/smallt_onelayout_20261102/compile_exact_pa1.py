"""Compile-only adapter: the natural SC6W+PRMT WGS build of cand_pa1_nopace16.py (judge weights). NEVER submit."""
from pathlib import Path
import importlib.util
p = Path(__file__).with_name('cand_pa1_nopace16.py')
spec = importlib.util.spec_from_file_location('pa1_compile_exact', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_ext = m._ext

def prepare(weights):
    return m.prepare(weights)

def kernel_fn(data, state):
    return m.kernel_fn(data, state)

def _main_defines(sfx):
    return tuple(m.MAIN_DEFINES) + ('-DOKC_SC6W=1',) + (() if sfx else ('-DOKC_PRMTSC=1',))
