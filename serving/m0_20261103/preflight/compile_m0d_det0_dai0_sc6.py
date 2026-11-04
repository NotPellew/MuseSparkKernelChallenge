"""Compile-only adapter (dev/tools/preflight.py): M0d module, OKC_MRND=2, OKC_DET=0 (token proof: device code must equal M0c's same build), Arm A off, SC6 + PRMT. NEVER submit."""
from pathlib import Path
import importlib.util
p = (Path(__file__).resolve().parent / '../out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py').resolve()
spec = importlib.util.spec_from_file_location('compile_m0d_det0_dai0_sc6_pf', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_ext = m._ext


def prepare(weights):
    raise RuntimeError("compile-only adapter")


def kernel_fn(data, state):
    raise RuntimeError("compile-only adapter")


def _main_defines(sfx):
    return tuple(m.MAIN_DEFINES) + ('-DOKC_SC6W=1', '-DOKC_WGSDAI=0', '-DOKC_MRND=2', '-DOKC_DET=0',) + (() if sfx else ('-DOKC_PRMTSC=1',))
