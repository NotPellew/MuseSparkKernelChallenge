"""CPU-only sm_90a build time of the combined C1 + SL2 module (csl2) and of SL2 alone: base file vs the o12 port, each in a
fresh extensions dir, twice in alternating order (the PREP_EST_S["csl2"] / ["sl2"] delta).
usage (repo root): OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python problems/decode_layer/o15/build_time_csl2.py <base.py> <port.py>"""
import ast
import os
import sys
import tempfile
import time


def grab(path):
    ns = {}
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("_SL2_CU", "_SL2_DECL", "_C1_CU", "_C1_DECL")
                                                for t in node.targets):
            exec(compile(ast.Module([node], []), "x", "exec"), ns)
    return ns


def build(ns, kind, tag):
    from torch.utils.cpp_extension import load_inline
    os.environ["TORCH_EXTENSIONS_DIR"] = tempfile.mkdtemp(prefix="bt_")
    if kind == "csl2":
        cu, decl, fns = ns["_C1_CU"] + "\n" + ns["_SL2_CU"], ns["_C1_DECL"] + "\n" + ns["_SL2_DECL"], ["c1_launch", "sl_launch", "sl_clusters"]
    else:
        cu, decl, fns = ns["_SL2_CU"], ns["_SL2_DECL"], ["sl_launch", "sl_clusters"]
    t0 = time.time()
    load_inline(name=f"bt_{kind}_{tag}", cpp_sources=decl, cuda_sources=cu, functions=fns,
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return time.time() - t0


base, port = grab(sys.argv[1]), grab(sys.argv[2])
for kind in ("csl2", "sl2"):
    tb, tp = [], []
    for r in range(2):
        for which in (("b", "p") if r == 0 else ("p", "b")):
            t = build(base if which == "b" else port, kind, f"{which}{r}")
            (tb if which == "b" else tp).append(t)
            print(f"[bt] {kind} {'base' if which == 'b' else 'port'} round {r}: {t:.1f}s", flush=True)
    print(f"[bt] {kind} base {min(tb):.1f}s port {min(tp):.1f}s ratio {min(tp) / min(tb):.3f}", flush=True)
