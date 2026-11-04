"""Compile-only adapter (dev/tools/preflight.py), the reviewed_r7 module: the generated M0 module, WGS + SC6W + PRMTSC (SC6-eligible layers). NEVER submit."""
from pathlib import Path
import importlib.util
p = (Path(__file__).resolve().parent / '../reviewed_r7/out/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py').resolve()
spec = importlib.util.spec_from_file_location('m0_sc6_r7_pf', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_ext = m._ext


def prepare(weights):
    raise RuntimeError("compile-only adapter")


def kernel_fn(data, state):
    raise RuntimeError("compile-only adapter")


def _main_defines(sfx):
    return tuple(m.MAIN_DEFINES) + ('-DOKC_SC6W=1',) + (() if sfx else ('-DOKC_PRMTSC=1',))
