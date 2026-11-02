#!/usr/bin/env python3
"""Compile-only preflight of the two imported v18 kernels (qkv_gate m=32 and m=128) of cand_hyb.py.

Reuses dev/tools/preflight.py (judge nvcc 13.0.88, -cubin -arch=sm_90a, header shim, SASS/ptxas report) but, instead of its
generic entry points, imports cand_hyb.py with load_inline hooked and calls only the two build functions of the exec'd v18
extract (the same functions prepare() runs). Nothing is launched. Usage (via dev/gpurun, see NOTES.md):
    OKC_MEM=11G OKC_NOLOCK=1 OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 dev/gpurun .venv/bin/python pf_hyb.py cand_hyb.py --jobs 1
"""
import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("preflight_tool", ROOT / "dev/tools/preflight.py")
pf = importlib.util.module_from_spec(spec)
sys.modules["preflight_tool"] = pf
spec.loader.exec_module(pf)
_orig = pf.collect_builds


def collect(path, work):
    import hashlib, re, traceback
    import torch
    import torch.utils.cpp_extension as ce

    torch.cuda.get_device_capability = lambda *a, **k: (9, 0)
    recorded, errors = [], []

    def hook(name, cpp_sources=None, cuda_sources=None, functions=None, extra_cflags=None, extra_cuda_cflags=None, **kw):
        tag = hook.tag or f"import{len(recorded)}"
        no_impl = bool(kw.get("no_implicit_headers"))
        src = pf.cuda_text(cuda_sources, no_impl)
        flags = pf.filter_flags(extra_cuda_cflags)
        rec = {"tag": tag, "name": str(name), "flags": flags, "no_implicit_headers": no_impl, "has_cuda": bool(src.strip())}
        raw = src.encode()
        rec["key"] = hashlib.sha256(raw + b"\0" + "\n".join(flags).encode()).hexdigest()
        dest = work / "src" / f"{len(recorded):02d}_{tag}.cu"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        rec["src"], rec["nbytes"] = str(dest), len(raw)
        recorded.append(rec)
        return pf.Stub()

    hook.tag = None
    ce.load_inline = hook
    spec2 = importlib.util.spec_from_file_location("cand_hyb_pf", path)
    mod = importlib.util.module_from_spec(spec2)
    sys.modules["cand_hyb_pf"] = mod
    try:
        spec2.loader.exec_module(mod)
        ns = mod._hq_ns()
    except Exception:
        errors.append("import: " + traceback.format_exc().strip().splitlines()[-1])
        return recorded, errors
    for tag, fn in (("v18_m32x_qkv", ns["tt_v10_m32x__q_build"]),
                    ("v18_qkvbig_cfg0", lambda: ns["tt_v14_qkv_build_qkv"](ns["tt_v14_qkv_EXPERIMENT_CONFIGS"]))):
        hook.tag = tag
        try:
            fn()
        except Exception:
            errors.append(f"{tag}: " + traceback.format_exc().strip().splitlines()[-1])
    return recorded, errors


pf.collect_builds = collect
sys.exit(pf.main(sys.argv[1:]))
