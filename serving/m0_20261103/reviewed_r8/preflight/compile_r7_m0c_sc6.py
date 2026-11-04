"""Compile-only adapter (dev/tools/preflight.py), the reviewed_r7 module: M0c module, OKC_MRND=2, Arm A on, SC6 + PRMT (the M0c serving build). NEVER submit."""
from pathlib import Path
import importlib.util
p = (Path(__file__).resolve().parent / '../reviewed_r7/out_m0c/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py').resolve()
spec = importlib.util.spec_from_file_location('compile_m0c_sc6_r7_pf', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_ext = m._ext


def prepare(weights):
    raise RuntimeError("compile-only adapter")


def kernel_fn(data, state):
    raise RuntimeError("compile-only adapter")


def _main_defines(sfx):
    return tuple(m.MAIN_DEFINES) + ('-DOKC_SC6W=1', '-DOKC_MRND=2',) + (() if sfx else ('-DOKC_PRMTSC=1',))
