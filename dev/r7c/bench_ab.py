"""Local A/B of clsk vs lzk (dev/r7, read-only) at the same structure: CUDA-graph replay, L2 flushed, median of reps.
usage: dev/gpurun .venv-judge/bin/python dev/r7c/bench_ab.py <clsk cand> <lzk cand>"""
import importlib.util
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "dev", "r5"))
import mock_libs  # noqa: E402

mock_libs.install()
import reference  # noqa: E402


def load(p, name):
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


A = load(sys.argv[1], "ca")
B = load(sys.argv[2], "cb")
A._clsk_build()
B._lzk_build()
W = reference.generate_weights(reference.WEIGHTS_SEED)
flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")


def gt(fn, reps=31):
    return A._graph_time(fn, flush, reps)


for layer, m in (("pooler", 8), ("pooler", 1), ("qkv_gate", 1)):
    w = W[layer]
    n, k = w.shape
    cz = A._clsk_compress(w)
    st = {"cz": {"L": cz}}
    enc, why = B._lzk_encode(w)
    x = torch.randn((m, k), device="cuda").to(torch.bfloat16)
    res = []
    for (avar, bvar, s) in ((2, 2, 1), (0, 0, 2), (0, 0, 1)):
        A._clsk_exlist(cz, A.CLSK_VARS[avar][1], s)
        fa = lambda: A._clsk_run((avar, s, 1, 0), x, "L", n, st)
        fb = lambda: B._lzk_run((bvar, s, 1, 0), x, enc, n)
        ta = [gt(fa) for _ in range(3)]
        tb = [gt(fb) for _ in range(3)]
        lp = A._lsk_pack(w)
        A._lsk_build()
        fl = lambda: A._lsk_run((0, s, 1, 0), x, lp, n, False)
        tl = [gt(fl) for _ in range(3)]
        res.append(f"{A.CLSK_VARS[avar]} S{s}: clsk {min(ta):.1f} lzk {min(tb):.1f} lsk(L0) {min(tl):.1f}")
    print(layer, m, " | ".join(res), flush=True)
