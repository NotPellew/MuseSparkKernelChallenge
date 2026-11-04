"""Compile-only adapter (dev/tools/preflight.py): M0b module, OKC_MRND=1, Arm A off, plain PRMT scales (no SC6). NEVER submit."""
from pathlib import Path
import importlib.util
p = (Path(__file__).resolve().parent / '../out_m0b/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py').resolve()
spec = importlib.util.spec_from_file_location('compile_m0b_dai0_plain_pf', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_ext = m._ext


def prepare(weights):
    raise RuntimeError("compile-only adapter")


def kernel_fn(data, state):
    raise RuntimeError("compile-only adapter")


def _main_defines(sfx):
    return tuple(m.MAIN_DEFINES) + ('-DOKC_WGSDAI=0', '-DOKC_MRND=1',) + (() if sfx else ('-DOKC_PRMTSC=1',))
