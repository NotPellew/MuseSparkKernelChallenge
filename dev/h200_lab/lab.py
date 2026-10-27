"""H200 lab runner (measurement only).

run(modules, budget_s, max_chars, only=None, allow_risky=True)
  modules: objects (modules or namespaces) with EXPERIMENTS = [dict(name, fn, est_s, risky, doc), ...]
  Runs safe experiments in module order, then risky ones last; skips any whose est_s exceeds the time left;
  catches exceptions; synchronizes after each (a failed sync = sticky CUDA error -> stop); frees memory;
  prints one header line, then one line per result prefixed "LAB <name> ", capped at max_chars in total.

Standalone (local): python run_local.py exp_env.py exp_launch.py --budget 100 [--only a,b] [--no-risky]
"""
import gc
import importlib
import time

import torch

import labutil as LU


def _out(state, line):
    if state["chars"] + len(line) + 1 > state["max_chars"]:
        if not state["trunc"]:
            state["trunc"] = True
            print("LAB runner TRUNC max_chars reached", flush=True)
        return
    state["chars"] += len(line) + 1
    print(line, flush=True)


def _lib_line():
    parts = []
    for mod in ("flashinfer", "deep_gemm", "sgl_kernel", "hpc", "sglang", "cuda.bindings", "pynvml", "cutlass",
                "cupti"):
        try:
            m = importlib.import_module(mod)
            v = getattr(m, "__version__", None) or getattr(m, "VERSION", None) or "y"
            parts.append(f"{mod}={str(v)[:24]}")
        except Exception:
            parts.append(f"{mod}=no")
    return " ".join(parts)


def run(modules, budget_s=200.0, max_chars=12000, only=None, allow_risky=True, header=True):
    t_start = time.time()
    state = dict(chars=0, max_chars=int(max_chars), trunc=False)
    LU.set_deadline(t_start + budget_s)
    if isinstance(only, str):
        only = [s for s in only.split(",") if s]
    exps = []
    for m in modules:
        for e in getattr(m, "EXPERIMENTS", []):
            if only and e["name"] not in only:
                continue
            if e.get("risky") and not allow_risky:
                continue
            exps.append(e)
    exps = [e for e in exps if not e.get("risky")] + [e for e in exps if e.get("risky")]
    if header:
        try:
            _out(state, "LAB hdr " + LU.gpu_line())
            _out(state, "LAB hdr libs " + _lib_line() + f" budget={budget_s:.0f}s n={len(exps)}")
        except Exception as ex:
            _out(state, f"LAB hdr ERR {type(ex).__name__}: {str(ex)[:160]}")
    for e in exps:
        name = e["name"]
        left = t_start + budget_s - time.time()
        est = float(e.get("est_s", 10.0))
        if est > left:
            _out(state, f"LAB {name} SKIP budget est={est:.0f}s left={left:.0f}s")
            continue

        def emitter(line, _n=name):
            _out(state, f"LAB {_n} {line}")

        LU._S["emit"] = emitter
        t0 = time.time()
        try:
            lines = e["fn"](left) or []
            for ln in lines:
                emitter(ln)
        except Exception as ex:
            msg = str(ex).replace("\n", " | ")[:240]
            emitter(f"ERR {type(ex).__name__}: {msg}")
        LU._S["emit"] = None
        sticky = False
        try:
            torch.cuda.synchronize()
        except Exception as ex:
            sticky = True
            _out(state, f"LAB {name} STICKY {type(ex).__name__}: {str(ex)[:160]}")
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        _out(state, f"LAB {name} done {time.time() - t0:.1f}s")
        if sticky:
            _out(state, "LAB runner STOP after sticky error")
            break
    try:
        LU.cleanup()
    except Exception:
        pass
    _out(state, f"LAB runner total {time.time() - t_start:.1f}s chars={state['chars']}")
    return state
