"""Generate a gemm_largeT candidate = rebase/cand_vj_np2b.py (read only, md5-checked; np2c is not a safe base, job 0393) + CUTLASS 3.x sm90 TMA
warp-specialized GEMMs for the dense projections above 32 tokens (pooler+router, unpooler, o), where np2c runs
cuBLAS / cuBLASLt / v18 kernels at 55-65 % of the memory / tensor ridge (ROOFLINE_np2b.md OP4).

CUTLASS: the judge image's own copy (flashinfer/data/cutlass, CUTLASS 4.5.0, BSD-3-Clause, Copyright (c) 2017-2025
NVIDIA CORPORATION & AFFILIATES); only headers are used, the instantiations are this file's.

Edits (tagged "NotPellew glt"):
  * header lines (provenance, CUTLASS notice);
  * a CUTLASS source block + builder (one .cu per variant, built in prepare's nvcc thread pool, deadline-admitted);
  * dense(): at 32 < T <= GLT_MAX_T, a (bucket, matrix) pick in GLT_PICK runs the CUTLASS GEMM (pooler+router FP32
    out as np2c's torch.mm(out_dtype=float32); unpooler / o BF16 out as np2c's v18 / cuBLASLt routes);
  * prepare(): per-matrix FP64 self-check at several T (incl. non-bucket T); a failing matrix keeps np2c's path.

usage: python3 problems/decode_layer/gemm_largeT/make_glt.py <out.py> [pick-json]
"""
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "rebase" / "cand_vj_np2b.py"   # np2c is unsafe as a base (orchestrator, job 0393: read-only fence dirty)
NP2B_MD5 = "37a338910e963c3c0c5640f288f0051c"
sys.path.insert(0, str(HERE / "lab"))
import cutl  # noqa: E402

s = SRC.read_text()
if hashlib.md5(s.encode()).hexdigest() != NP2B_MD5:
    sys.exit("cand_vj_np2b.py is not the np2b this generator was written for")
out_path = pathlib.Path(sys.argv[1])
# GLT_PICK: (bucket T, matrix) -> (variant id, decomp, splits, raster, swizzle, reduction)
picks = json.loads(pathlib.Path(sys.argv[2]).read_text()) if len(sys.argv) > 2 else {}
PICK = {(int(k.split(",")[0]), k.split(",")[1]): tuple(v) for k, v in picks.items()}
used = sorted({p[0] for p in PICK.values()})
VS = [v for v in cutl.VARIANTS if v[0] in used]
# only the output dtypes each variant needs
NEED = {}
for (t, name), p in PICK.items():
    NEED.setdefault(p[0], set()).add("f32" if name == "pr" else "bf16")


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:100]!r}")
    s = s.replace(old, new)


def variant_src(v):
    return cutl.variant_src(v, NEED[v[0]])


def binding_src():
    return cutl.binding_src(VS, NEED)


if PICK:
    tag = hashlib.md5((binding_src() + "".join(variant_src(v) for v in VS)).encode()).hexdigest()[:8]
    block = f'''

# ---- NotPellew glt: CUTLASS 3.x sm90 GEMMs for the dense projections above 32 tokens (gemm_largeT/make_glt.py) ----
# CUTLASS headers: the judge image's flashinfer/data/cutlass (CUTLASS 4.5.0), BSD-3-Clause,
# Copyright (c) 2017-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved. (Redistribution and use in source and
# binary forms, with or without modification, are permitted under the BSD-3-Clause conditions; the headers are not
# copied into this file, only included at build time.)
GLT_MAX_T = 256
GLT_S = 150.0        # the CUTLASS build is admitted only if it is done this many seconds after prepare starts
GLT_TOL = 1e-2       # per-matrix FP64 self-check (BF16 output rel L2 ~2e-3, FP32 output ~1e-5)
GLT_PICK = {PICK!r}
GLT_VARIANT_SRC = {{{", ".join(f"{v[0]}: {variant_src(v)!r}" for v in VS)}}}
GLT_BINDING_SRC = {binding_src()!r}
GLT_NAME = "glt_cutl_{tag}"
_GLT_LAYER = {{"pr": "pr", "un": "unpool", "o": "o"}}
_glt_ext = None


def _glt_build():
    """One .cu per variant in the extension's build dir (ninja builds them in parallel), then torch's load()."""
    global _glt_ext
    import os as _gos
    from torch.utils.cpp_extension import _get_build_directory, load as _tload
    try:
        import flashinfer as _fi
        root = _gos.path.join(_gos.path.dirname(_fi.__file__), "data", "cutlass")
    except Exception:  # noqa: BLE001
        root = "/opt/sglang/lib/python3.12/site-packages/flashinfer/data/cutlass"
    d = _get_build_directory(GLT_NAME, False)
    _gos.makedirs(d, exist_ok=True)
    paths = []
    for fn, txt in [("main.cpp", GLT_BINDING_SRC)] + [(f"v{{k}}.cu", v) for k, v in sorted(GLT_VARIANT_SRC.items())]:
        p = _gos.path.join(d, fn)
        if not _gos.path.exists(p) or open(p).read() != txt:
            with open(p, "w") as f:
                f.write(txt)
        paths.append(p)
    _glt_ext = _tload(name=GLT_NAME, sources=paths,
                      extra_include_paths=[_gos.path.join(root, "include"), _gos.path.join(root, "tools", "util", "include")],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr",
                                         "-DNDEBUG", "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1", "-Xcompiler=-fno-strict-aliasing"],
                      extra_cflags=["-O3"], verbose=False)
    return _glt_ext


def _glt_pick(state, name, T):
    if state is None or not (32 < T <= GLT_MAX_T) or state.get("glt_ws") is None or name not in state.get("glt_ok", ()):
        return None
    return GLT_PICK.get((_bucket(T), name))


def _glt_run(state, name, x, w, T, pick):
    N, K = w.shape
    out = torch.empty((T, N), device=x.device, dtype=torch.float32 if name == "pr" else torch.bfloat16)
    rc = _glt_ext.run(pick[0], x, w, out, state["glt_ws"], pick[1], pick[2], pick[3], pick[4], state["nsm"], pick[5])
    if rc != 0:
        raise RuntimeError(f"glt CUTLASS GEMM {{name}} T={{T}} failed: {{rc}}")
    return out


def _glt_prepare(st, t0, th):
    """Join the build thread (deadline GLT_S), size the workspace, FP64 self-check each matrix at several T."""
    import time as _t
    st["glt_ws"], st["glt_ok"] = None, set()
    th.join(timeout=max(0.0, GLT_S - (_t.time() - t0)))
    if th.is_alive() or _glt_ext is None:
        print(f"[glt] CUTLASS build not ready at {{_t.time() - t0:.0f}}s: np2c paths", flush=True)
        return
    need = 0
    for (tb, name), p in GLT_PICK.items():
        w = st[_GLT_LAYER[name]]
        for T in range(33, GLT_MAX_T + 1):
            if _bucket(T) == tb:
                need = max(need, _glt_ext.ws(p[0], name == "pr", T, w.shape[0], w.shape[1], p[1], p[2], p[3], p[4],
                                            st["nsm"], p[5]))
    if need < 0:
        print("[glt] a pick is not instantiated: np2c paths", flush=True)
        return
    st["glt_ws"] = torch.zeros(max(need, 256), device=st["qkv"].device, dtype=torch.uint8)
    g = torch.Generator(device=st["qkv"].device).manual_seed(4721)
    worst = {{}}
    for name in sorted({{n for (_, n) in GLT_PICK}}):
        w = st[_GLT_LAYER[name]]
        ok = True
        for T in (33, 65, 100, 128, 129, 200, 255, 256):
            p = GLT_PICK.get((_bucket(T), name))
            if p is None:
                continue
            x = (torch.randn(T, w.shape[1], generator=g, device=w.device) * 0.5).to(torch.bfloat16)
            try:
                out = _glt_run(st, name, x, w, T, p)
                ref = x.double() @ w.double().T
                rel = float((out.double() - ref).norm() / ref.norm())
            except Exception as ex:  # noqa: BLE001
                rel = float("inf")
                print(f"[glt] {{name}} T={{T}}: {{repr(ex)[:120]}}", flush=True)
            worst[name] = max(worst.get(name, 0.0), rel)
            ok = ok and rel < GLT_TOL
        if ok:
            st["glt_ok"].add(name)
    torch.cuda.synchronize()
    print(f"[glt] enabled {{sorted(st['glt_ok'])}} worst rel {{worst}} ws {{need >> 10}} KB at {{_t.time() - t0:.1f}}s",
          flush=True)
# ---- end NotPellew glt ----
'''
    # the block goes right before dense()
    sub('\ndef dense(x, w, T, state=None, name=None):', block + '\ndef dense(x, w, T, state=None, name=None):')
    # dense(): CUTLASS pick above 32 tokens, before np2c's routes
    sub('''    if name in ("o", "un") and _np2_v18_use(state, name, T):   # NotPellew np2 N2 (BF16 out, as SGLang's GEMM)''',
        '''    gp = _glt_pick(state, name, T)   # NotPellew glt: CUTLASS sm90 GEMM (pr FP32 out as torch.mm below; un / o BF16)
    if gp is not None:
        return _glt_run(state, name, x, w, T, gp).view(1, T, N), 1
    if name in ("o", "un") and _np2_v18_use(state, name, T):   # NotPellew np2 N2 (BF16 out, as SGLang's GEMM)''')
    # prepare(): start the build with the other nvcc threads, check after v18
    sub('''    ths = [threading.Thread(target=_build, args=(f,)) for f in (_att7, _moe, _moe_tiny, _moe_tiny2, _moe_mid)]  # ~85 s of nvcc, in parallel
    for th in ths:
        th.start()''', '''    ths = [threading.Thread(target=_build, args=(f,)) for f in (_att7, _moe, _moe_tiny, _moe_tiny2, _moe_mid)]  # ~85 s of nvcc, in parallel
    for th in ths:
        th.start()
    glt_th = threading.Thread(target=_build, args=(_glt_build,))   # NotPellew glt: CUTLASS GEMMs (joined in _glt_prepare)
    glt_th.start()''')
    sub('''    _np2_v18_prepare(weights, st, _np_t0)   # NotPellew np2 N3 (deadline-admitted; np1 behaviour if skipped / failed)
    return st''', '''    _np2_v18_prepare(weights, st, _np_t0)   # NotPellew np2 N3 (deadline-admitted; np1 behaviour if skipped / failed)
    _glt_prepare(st, _np_t0, glt_th)        # NotPellew glt (deadline-admitted; np2c paths if skipped / failed)
    if st.get("glt_ok"):
        _np_warm(st)
    return st''')
    sub('''# Full list and evidence: problems/decode_layer/rebase/NOTES.md (REVIEW GUIDE).
#''', '''# Full list and evidence: problems/decode_layer/rebase/NOTES.md (REVIEW GUIDE).
# NotPellew glt (problems/decode_layer/gemm_largeT/make_glt.py): CUTLASS 3.x sm90 GEMMs (headers from the judge image's
# flashinfer copy of CUTLASS 4.5.0, BSD-3-Clause, Copyright (c) 2017-2025 NVIDIA CORPORATION & AFFILIATES) for the
# pooler+router / unpooler / o projections above 32 tokens. Same math (BF16 x BF16, FP32 accumulation; FP32 / BF16
# out exactly as the np2c routes they replace).
#''')
    # extension names: keep np2c's builds shared (the glt module has its own name)
out_path.write_text(s)
print(f"wrote {out_path} md5 {hashlib.md5(s.encode()).hexdigest()} picks {PICK} variants {[v[0] for v in VS]}")
