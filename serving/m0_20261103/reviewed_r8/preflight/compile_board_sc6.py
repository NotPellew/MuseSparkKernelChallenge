"""Compile-only adapter (dev/tools/preflight.py): cand_wgs_armA.py, WGS + SC6W + PRMTSC. NEVER submit."""
from pathlib import Path
import importlib.util
p = (Path(__file__).resolve().parent / '../../../problems/moe_w4a16/smallt_onelayout_20261102/cand_wgs_armA.py').resolve()
spec = importlib.util.spec_from_file_location('board_sc6_pf', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_ext = m._ext


def prepare(weights):
    raise RuntimeError("compile-only adapter")


def kernel_fn(data, state):
    raise RuntimeError("compile-only adapter")


def _main_defines(sfx):
    return tuple(m.MAIN_DEFINES) + ('-DOKC_SC6W=1',) + (() if sfx else ('-DOKC_PRMTSC=1',))
