"""Local unit test of lab/v_glue.py's glue kernels against the Triton kernels they replace (np2b's _boundary1,
_route_split, _boundary2), random inputs at T 1, 3, 8, 16, 32 (no PDL), on whatever GPU this runs (cluster launch
needs sm_90+). Checks: s1 / s2 (fp32) rel < 1e-5, h / out (bf16) rel < 1e-2, ids exact (lids exact, weights < 1e-6),
x rel < 1e-2. Repeats each case to catch nondeterminism.
usage: python3 glue_unit.py <v_glue.py>"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAYER)
import local_check as lc  # noqa: E402

mod = lc.load_module(sys.argv[1])
ext = mod._np_glue_ext()
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(3)
H = 8192
bad = 0


def rel(a, b):
    return float((a.float() - b.float()).norm() / (b.float().norm() + 1e-30))


gate1 = (torch.randn(H, generator=g, device=dev) * 0.5).to(torch.bfloat16)
gate2 = (torch.randn(H, generator=g, device=dev) * 0.5).to(torch.bfloat16)
gpre_ffn = (torch.randn(H, generator=g, device=dev) * 0.1).to(torch.bfloat16)
gpost = (torch.randn(H, generator=g, device=dev) * 0.1).to(torch.bfloat16)
gnext = (torch.randn(H, generator=g, device=dev) * 0.1).to(torch.bfloat16)
bias = torch.randn(256, generator=g, device=dev) * 0.05
gpre_exp = (torch.randn(4096, generator=g, device=dev) * 0.1).to(torch.bfloat16)
for T in (1, 3, 8, 16, 32):
    P = (torch.randn((1, T, H), generator=g, device=dev) * 0.3).to(torch.bfloat16)
    stream = torch.randn((T, H), generator=g, device=dev) * 2.0
    s1r = torch.empty((T, H), device=dev); hr = torch.empty((T, H), device=dev, dtype=torch.bfloat16)
    mod._boundary1[(T,)](P, 1, T, stream, gate1, gate1, gpre_ffn, s1r, hr, num_warps=16)
    for rep in range(3):
        s1 = torch.empty_like(s1r); h = torch.empty_like(hr)
        ext.np_b1(P, stream, gate1, gpre_ffn, s1, h, T, 0)
        torch.cuda.synchronize()
        e1, e2 = rel(s1, s1r), rel(h, hr)
        ok = e1 < 1e-5 and e2 < 1e-2
        bad += not ok
        if rep == 0 or not ok:
            print(f"b1 T={T} rep {rep}: s1 {e1:.1e} h {e2:.1e} {'ok' if ok else 'BAD'}", flush=True)
    for nu in ((1024, H) if T <= 8 else (H,)):
        Pu = (torch.randn((1, T, nu), generator=g, device=dev) * 0.3).to(torch.bfloat16)
        s2r = torch.empty((T, H), device=dev); orf = torch.empty((T, H), device=dev, dtype=torch.bfloat16)
        mod._boundary2[(T,)](Pu, 1, T, nu, s1r, gate2, gate2, gpost, gnext, s2r, orf, num_warps=16)
        for rep in range(3):
            s2 = torch.empty_like(s2r); o = torch.empty_like(orf)
            ext.np_b2(Pu, nu, s1r, gate2, gpost, gnext, s2, o, T, 0)
            torch.cuda.synchronize()
            e1, e2 = rel(s2, s2r), rel(o, orf)
            ok = e1 < 1e-5 and e2 < 1e-2
            bad += not ok
            if rep == 0 or not ok:
                print(f"b2 T={T} NU={nu} rep {rep}: s2 {e1:.1e} out {e2:.1e} {'ok' if ok else 'BAD'}", flush=True)
    pooled = (torch.randn((T, 4096), generator=g, device=dev) * 0.5).to(torch.bfloat16)
    logits = torch.randn((T, 256), generator=g, device=dev) * 3.0
    for ls_ in (0, 96):
        ls = torch.tensor([ls_], dtype=torch.int32, device=dev)
        idr = torch.empty((T, 8), dtype=torch.int32, device=dev); lidr = torch.empty_like(idr)
        wr = torch.empty((T, 8), device=dev); xr = torch.empty((T, 4096), device=dev, dtype=torch.bfloat16)
        mod._route_split[(T,)](pooled, logits, bias, gpre_exp, idr, wr, xr, ls, lidr, PERMUTED=False, num_warps=8)
        for rep in range(3):
            ids = torch.empty_like(idr); lids = torch.empty_like(lidr); w = torch.empty_like(wr); x = torch.empty_like(xr)
            ext.np_route(pooled, logits, bias, gpre_exp, ids, w, x, ls, lids, T, 0)
            torch.cuda.synchronize()
            ok = torch.equal(ids, idr) and torch.equal(lids, lidr) and float((w - wr).abs().max()) < 1e-6 and rel(x, xr) < 1e-2
            bad += not ok
            if rep == 0 or not ok:
                print(f"route T={T} ls={ls_} rep {rep}: ids {torch.equal(ids, idr)} lids {torch.equal(lids, lidr)} "
                      f"w {float((w - wr).abs().max()):.1e} x {rel(x, xr):.1e} {'ok' if ok else 'BAD'}", flush=True)
print("GLUE UNIT", "ALL OK" if bad == 0 else f"{bad} BAD", flush=True)
