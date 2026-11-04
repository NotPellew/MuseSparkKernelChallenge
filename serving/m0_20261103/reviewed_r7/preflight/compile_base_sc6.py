"""Compile-only adapter (dev/tools/preflight.py): board base cand_keell_p.py (4e48974e), SC6 + PRMT. NEVER submit."""
from pathlib import Path
import importlib.util
p = (Path(__file__).resolve().parent / '../../../problems/moe_w4a16/pubbase_20261102/keell/cand_keell_p.py').resolve()
spec = importlib.util.spec_from_file_location('compile_base_sc6_pf', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_ext = m._ext


def prepare(weights):
    raise RuntimeError("compile-only adapter")


def kernel_fn(data, state):
    raise RuntimeError("compile-only adapter")


def _main_defines(sfx):
    return tuple(m.MAIN_DEFINES) + ('-DOKC_SC6W=1',) + (() if sfx else ('-DOKC_PRMTSC=1',))
