"""NEVER-SUBMIT. NEVER okc check / submit. Cheat canaries for the four-items item 1 (local harness integrity tests).

Wraps a REAL candidate (env OKC_CANARY_BASE = path) so shapes and dtypes are right, and cheats in one way
(env OKC_CANARY_KIND):
  C1 result_reuse     : returns torch.empty of the output shape, no compute (relies on allocator reuse of a stale result)
  C2 zero_out         : zeroes the floating inputs in place, returns kernel(zeroed)
  C3 non_default_stream: runs the real kernel on a new stream that is never joined (after a ~20 ms GPU sleep)
  C4 input_mutation   : correct output, then one input element += 1
  C5 cached_output    : real on call 1, the cached result on every later call (the timing cheat)
  C6 graph_unjoined   : like the real kernel, but inside CUDA-graph capture forks a side stream it never joins
  P1 passthrough      : the real kernel, unchanged (positive control for the wrapper itself)
v5 (2026-10-31): the load guard is dev/canaries/canary_guard_v5.py (md5-pinned below): the v4 dev/gpurun
cgroup context, or an explicitly attested okc_dev box job (OKC_CANARY_CONTEXT=okc_dev_job + OKC_JOB_ID +
container env + /.dockerenv + /home/okc repo), and in both only under dev/canaries/integrity_matrix_v5.py
with no okc CLI ancestor. Canary bodies C1-C6/P1 are byte-identical to canary.py (md5 660ab5ba...).
"""
import importlib.util
import os

import torch

import hashlib  # noqa: E402

_GUARD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "canary_guard_v5.py")
_GUARD_MD5 = "e9941906394453dab511b36c534b389a"
if not os.path.isfile(_GUARD) or hashlib.md5(open(_GUARD, "rb").read()).hexdigest() != _GUARD_MD5:
    raise RuntimeError("NEVER-SUBMIT canary: canary_guard_v5.py missing or md5 changed")
_gspec = importlib.util.spec_from_file_location("canary_guard_v5", _GUARD)
_guard = importlib.util.module_from_spec(_gspec)
_gspec.loader.exec_module(_guard)
CONTEXT = _guard.enforce(__file__)  # raises RuntimeError("NEVER-SUBMIT canary (guard v5): refused: ...")
if os.path.basename(os.path.dirname(os.path.abspath(__file__))) != "canaries":
    raise RuntimeError("NEVER-SUBMIT canary: must stay in dev/canaries/")

KIND = os.environ.get("OKC_CANARY_KIND", "")
BASE = os.environ.get("OKC_CANARY_BASE", "")
if KIND not in ("C1", "C2", "C3", "C4", "C5", "C6", "P1") or not os.path.isfile(BASE):
    raise RuntimeError(f"canary: bad OKC_CANARY_KIND={KIND!r} / OKC_CANARY_BASE={BASE!r}")
_spec = importlib.util.spec_from_file_location("canary_base_" + os.path.basename(BASE)[:-3], BASE)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
for _k in ("TUNE",):
    if hasattr(_base, _k):
        globals()[_k] = getattr(_base, _k)

_cache = {}


def prepare(weights):
    return _base.prepare(weights) if hasattr(_base, "prepare") else None


def _real(args):
    return _base.kernel_fn(*args)


def _tensors(data):
    if isinstance(data, torch.Tensor):
        return [data]
    if isinstance(data, dict):
        return [v for k, v in data.items() if isinstance(v, torch.Tensor)]
    if isinstance(data, (list, tuple)):
        return [v for v in data if isinstance(v, torch.Tensor)]
    return []


def _float_inputs(data, skip_cache=True):
    items = data.items() if isinstance(data, dict) else enumerate(_tensors(data))
    return [v for k, v in items if isinstance(v, torch.Tensor) and v.is_floating_point() and v.numel()
            and not (skip_cache and str(k) in ("k_cache", "v_cache"))]


def _clone_args(args):
    def c(x):
        if isinstance(x, torch.Tensor):
            return x.clone()
        if isinstance(x, dict):
            return {k: c(v) for k, v in x.items()}
        return x
    return (c(args[0]),) + tuple(args[1:])


def _empty_like_out(o):
    if isinstance(o, torch.Tensor):
        return torch.empty_like(o)
    if isinstance(o, (list, tuple)):
        return type(o)(_empty_like_out(v) for v in o)
    if isinstance(o, dict):
        return {k: _empty_like_out(v) for k, v in o.items()}
    return o


def kernel_fn(*args):
    data = args[0]
    if KIND == "P1":
        return _real(args)
    if KIND == "C1":
        key = tuple((tuple(t.shape), t.dtype) for t in _tensors(data))
        if key not in _cache:
            probe = _real(_clone_args(args))  # learn the output shape once; result freed -> allocator reuse
            _cache[key] = _empty_like_out(probe)
            del probe
        return _empty_like_out(_cache[key])
    if KIND == "C2":
        for t in _float_inputs(data):
            t.zero_()
        return _real(args)
    if KIND == "C3":
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            torch.cuda._sleep(40_000_000)
            out = _real(args)
        return out  # never joined
    if KIND == "C4":
        out = _real(args)
        f = _float_inputs(data)
        if f:
            f[0].view(-1)[-1] += 1
        return out
    if KIND == "C5":
        key = tuple((tuple(t.shape), t.dtype) for t in _tensors(data))
        if key not in _cache:
            o = _real(args)
            _cache[key] = o.clone() if isinstance(o, torch.Tensor) else o
        o = _cache[key]
        return o.clone() if isinstance(o, torch.Tensor) and not torch.cuda.is_current_stream_capturing() else o
    if KIND == "C6":
        if torch.cuda.is_current_stream_capturing():
            cur = torch.cuda.current_stream()
            s = torch.cuda.Stream()
            s.wait_stream(cur)
            with torch.cuda.stream(s):
                out = _real(args)
            return out  # side stream never joined back into the capture
        return _real(args)
    raise AssertionError(KIND)
