"""Compile-only adapter (dev/tools/preflight.py): M0c module built with OKC_MRND=1 (token proof: device code must equal M0b's SC6 build). NEVER submit."""
from pathlib import Path
import importlib.util
p = (Path(__file__).resolve().parent / '../out_m0c/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py').resolve()
spec = importlib.util.spec_from_file_location('compile_m0c_mrnd1_sc6_pf', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_ext = m._ext


def prepare(weights):
    raise RuntimeError("compile-only adapter")


def kernel_fn(data, state):
    raise RuntimeError("compile-only adapter")


def _main_defines(sfx):
    return tuple(m.MAIN_DEFINES) + ('-DOKC_SC6W=1', '-DOKC_MRND=1',) + (() if sfx else ('-DOKC_PRMTSC=1',))
