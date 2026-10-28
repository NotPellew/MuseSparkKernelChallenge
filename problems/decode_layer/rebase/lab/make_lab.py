"""Lab variants of the FROZEN candidate for the noise-aware A/B (dev box only, never submitted; the frozen file, the base
and make_h1.py are under review and are only read here).

  v_aa.py    A/A control: the frozen file with its CUDA extensions renamed (a separately built copy of itself)
  v_nnun.py  + unpooler with a prepare-time transposed BF16 copy (cuBLAS NN layout) for T in 33..128 (buckets 64, 128)
  v_v18.py   + the bf16 hybrid's v18 kernels (dev/r13_hybrid/cand_r13_hybrid_frozen.py; v18 = NathenFernandes/
               muse-bf16-proj @ 86aff75e, MIT) for qkv / o / unpooler for T in 65..256 (buckets 128, 256); prepare runs
               v18's own prepare (timed) and a numerics check vs FP64 per (layer, bucket); a mismatch keeps cuBLAS.
               LAB ONLY: v18 is loaded from the hybrid file at prepare time (a port would embed it with its license).

usage: python3 problems/decode_layer/rebase/lab/make_lab.py
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
FROZEN = (HERE.parent / "cand_vj_np1_frozen.py").read_text()


def must(s, a, b, n=1):
    c = s.count(a)
    if c != n:
        sys.exit(f"{c}x (want {n}): {a[:80]!r}")
    return s.replace(a, b)


def rename(s, tag):
    return s.replace('name=f"np1_', f'name=f"np1{tag}_')


# ---------------------------------------------------------------- A/A
(HERE / "v_aa.py").write_text(rename(FROZEN, "aa"))

# ---------------------------------------------------------------- NN unpooler
v = rename(FROZEN, "nn")
v = must(v, '    st["unpool_slice"] = weights["unpooler"][:1024].contiguous()\n',
         '    st["unpool_slice"] = weights["unpooler"][:1024].contiguous()\n'
         '    st["unpool_T"] = weights["unpooler"].t().contiguous()   # LAB nnun: [4096, 8192] row-major (cuBLAS NN)\n')
v = must(v, '''    if pick is True or pick == "bfp":       # above BFP_MAX_T a bfp pick runs as cuBLAS (measured in the chain)
        out = torch.mm(x, w.t(), out_dtype=torch.float32)
        return out.view(1, T, N), 1''', '''    if name == "un" and 32 < T and _bucket(T) <= 128 and state is not None and "unpool_T" in state:
        out = torch.mm(x, state["unpool_T"], out_dtype=torch.float32)   # LAB nnun: same values, NN layout
        return out.view(1, T, N), 1
    if pick is True or pick == "bfp":       # above BFP_MAX_T a bfp pick runs as cuBLAS (measured in the chain)
        out = torch.mm(x, w.t(), out_dtype=torch.float32)
        return out.view(1, T, N), 1''')
(HERE / "v_nnun.py").write_text(v)

# ---------------------------------------------------------------- v18 at T128 / T256
V18_HELPERS = '''

# ---- LAB v18 (dev box only) ----------------------------------------------------------------------------------------
_NP_V18_LAYERS = {"qkv": "qkv_gate", "o": "o", "un": "unpooler"}
_NP_V18_BUCKETS = (128, 256)


def _np_v18_load():
    import importlib.util
    import os
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    path = os.path.join(repo, "dev", "r13_hybrid", "cand_r13_hybrid_frozen.py")
    spec = importlib.util.spec_from_file_location("np_hyb_for_v18", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._hyb_load()


def _np_v18_prepare(weights, st):
    import time as _t
    t0 = _t.time()
    ns = _np_v18_load()
    w5 = {k: weights[k].detach().clone().contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")}
    s18 = ns["prepare"](w5)
    torch.cuda.synchronize()
    t1 = _t.time()
    st["v18"] = (ns["kernel_fn"], s18)
    ok = set()
    g = torch.Generator(device=st["qkv"].device).manual_seed(4714)
    for name, layer in _NP_V18_LAYERS.items():
        w = weights[layer]
        good = True
        for m in (65, 100, 128, 129, 200, 256):
            x = (torch.randn(m, w.shape[1], generator=g, device=w.device) * 0.5).to(torch.bfloat16)
            out = _np_v18_run(st, layer, x, m, w.shape[0], w.shape[1])
            ref = x.double() @ w.double().T
            rel = float((out.double() - ref).norm() / ref.norm())
            good = good and rel < 1e-2
        if good:
            ok.add(name)
    st["v18_ok"] = ok
    print(f"[lab v18] prepare {t1 - t0:.1f}s, checks {_t.time() - t1:.1f}s, enabled {sorted(ok)}", flush=True)


def _np_v18_run(st, layer, x, m, n, k):
    fn, s18 = st["v18"]
    return fn({"x": x, "config": {"layer": layer, "m": m, "n": n, "k": k}}, s18)


def _np_v18_use(state, name, T):
    return (state is not None and T > 32 and _bucket(T) in _NP_V18_BUCKETS and "v18" in state
            and name in state.get("v18_ok", ()))
'''
v = rename(FROZEN, "v18")
v = must(v, '''def dense(x, w, T, state=None, name=None):''', V18_HELPERS.lstrip("\n") + '''

def dense(x, w, T, state=None, name=None):''')
v = must(v, '''    if pick is True or pick == "bfp":       # above BFP_MAX_T a bfp pick runs as cuBLAS (measured in the chain)
        out = torch.mm(x, w.t(), out_dtype=torch.float32)
        return out.view(1, T, N), 1''', '''    if name in ("o", "un") and _np_v18_use(state, name, T):   # LAB v18: BF16 out, as SGLang's GEMM
        return _np_v18_run(state, _NP_V18_LAYERS[name], x, T, N, K).view(1, T, N), 1
    if pick is True or pick == "bfp":       # above BFP_MAX_T a bfp pick runs as cuBLAS (measured in the chain)
        out = torch.mm(x, w.t(), out_dtype=torch.float32)
        return out.view(1, T, N), 1''')
v = must(v, '''        elif qpick is True or qpick == "bfp":
            qkv = torch.mm(data["attn_input"], state["qkv"].t())''', '''        elif _np_v18_use(state, "qkv", T):   # LAB v18
            qkv = _np_v18_run(state, "qkv_gate", data["attn_input"], T, state["qkv"].shape[0], HIDDEN)
        elif qpick is True or qpick == "bfp":
            qkv = torch.mm(data["attn_input"], state["qkv"].t())''')
v = must(v, '''    _check_guards()            # after the tuner (every moe build) and the attention self-test
    return st
''', '''    _check_guards()            # after the tuner (every moe build) and the attention self-test
    _np_v18_prepare(weights, st)   # LAB v18 (timed; after everything else, before any capture)
    return st
''')
(HERE / "v_v18.py").write_text(v)
print("ok")
