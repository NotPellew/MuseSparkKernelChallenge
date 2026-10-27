"""Local correctness tests of the clsk kernel (sm_120 runs the same mma.sync/cluster code as the H200).
usage: dev/gpurun .venv-judge/bin/python dev/r7/test_clsk.py <cand.py> [--quick]"""
import importlib.util
import math
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "dev", "r5"))
import mock_libs  # noqa: E402

mock_libs.install()
import reference  # noqa: E402

spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
QUICK = "--quick" in sys.argv
dev = "cuda"
assert mod._clsk_build() is not None, mod._CLSK_ERR
mod._lsk_build()
fails = []


def run(cz, var, s, x, n, ev=1):
    st = {"cz": {"L": cz}}
    mod._clsk_exlist(cz, mod.CLSK_VARS[var][1], s)
    return mod._clsk_run((var, s, ev, 0), x, "L", n, st)


def probe_all(cz, w, var, s, p=None, cols=None, tag=""):
    """every column (or `cols`) through one-hot rows 2^p: out must equal 2^p * W[:, col] bit-exactly"""
    n, k = w.shape
    nb = mod.CLSK_VARS[var][0]
    mrows = 2 * nb * 8
    cols = torch.arange(k, device=dev) if cols is None else cols
    bad = 0
    for i0 in range(0, cols.numel(), mrows):
        cc = cols[i0:i0 + mrows]
        m = cc.numel()
        x = torch.zeros((m, k), device=dev, dtype=torch.bfloat16)
        pw = torch.tensor([2.0 ** ((r % 5) - 1 if p is None else p) for r in range(m)], device=dev)
        x[torch.arange(m, device=dev), cc] = pw.to(torch.bfloat16)
        out = run(cz, var, s, x, n)
        exp = (w[:, cc].T.float() * pw[:, None]).to(torch.bfloat16)
        ok = (out.view(torch.int16) == exp.view(torch.int16)) | ((out == 0) & (exp == 0))
        bad += int((~ok).sum())
    torch.cuda.synchronize()
    msg = f"probe {tag} var{var} S{s}: {cols.numel()} cols, {bad} mismatches"
    print(msg, flush=True)
    if bad:
        fails.append(msg)


def gemm(cz, w, var, s, m, tag="", x=None):
    n, k = w.shape
    x = torch.randn((m, k), device=dev).to(torch.bfloat16) if x is None else x
    out = run(cz, var, s, x, n)
    ref = x.double() @ w.double().T
    e = float((out.double() - ref).norm() / ref.norm())
    eb = float((torch.nn.functional.linear(x, w).double() - ref).norm() / ref.norm())
    ok = e <= max(1.3 * eb, 1e-6) and bool(torch.isfinite(out).all())
    if not ok:
        fails.append(f"gemm {tag} var{var} S{s} m{m}: err {e:.2e} vs F.linear {eb:.2e}")
    return e, eb


t0 = time.time()
W = reference.generate_weights(reference.WEIGHTS_SEED)
# ---- 1. real weights: stats
czs = {}
for layer in ("qkv_gate", "o", "pooler", "unpooler"):
    cz = mod._clsk_compress(W[layer])
    assert cz["ok"], cz
    caps = {f"r{r}S{s}": mod._clsk_exlist(cz, r, s)[1] for r in (1, 2) for s in (1, 2, 4, 8)}
    cz["ex"] = {}
    n, k = W[layer].shape
    print(f"{layer}: E0={cz['e0']} exc={cz['nexc']} ({cz['nexc'] / n / k:.2e}) zeros={int((W[layer] == 0).sum())} "
          f"planes {cz['planes'].numel() / 2**20:.1f} MB vs {n * k * 2 / 2**20:.1f} MB capl {caps}", flush=True)
    czs[layer] = cz
# ---- 2. exhaustive probe (every weight, bit-exact) on the real weights
cfgs = [(0, 1), (3, 2), (5, 4), (11, 8)] if not QUICK else [(0, 2)]
for layer, cz in czs.items():
    for var, s in cfgs:
        if var in mod.CLSK_VARS and s <= W[layer].shape[1] // 64:
            probe_all(cz, W[layer], var, s, tag=layer)
# ---- 3. random GEMM, every variant x S x m
for layer, cz in czs.items():
    worst = 0.0
    for var, (nb, rbw, d, mb) in mod.CLSK_VARS.items():
        for s in (1, 2, 4, 8):
            for m in (1, 3, 8, 9, 16, 17, 24, 32):
                if m > 2 * nb * 8 or (QUICK and m not in (1, 9, 32)):
                    continue
                e, eb = gemm(cz, W[layer], var, s, m, tag=layer)
                worst = max(worst, e / max(eb, 1e-12))
    print(f"gemm {layer}: worst err / F.linear err = {worst:.3f}", flush=True)
# unpooler first 1024 rows (m <= 8 path uses n = 1024)
for var in (0, 3):
    x = torch.randn((8, 4096), device=dev).to(torch.bfloat16)
    out = run(czs["unpooler"], var, 4, x, 1024)
    ref = x.double() @ W["unpooler"][:1024].double().T
    e = float((out.double() - ref).norm() / ref.norm())
    print(f"unpooler n=1024 var{var}: err {e:.2e}")
    if e > 3e-3:
        fails.append(f"unp1024 var{var} {e}")
# ---- 4. adversarial weights (guard bypassed)
mod.CLSK_MAX_EXC = 1.0
g = torch.Generator(device=dev).manual_seed(11)
n, k = 256, 4096
w = (torch.randn((n, k), device=dev, generator=g) / 64).to(torch.bfloat16)
specials = torch.tensor([0.0, -0.0, 2.0 ** -133, -(2.0 ** -130), 2.0 ** -126, 1e-30, -1e-20, 2.0 ** -60, 2.0 ** 20,
                         -(2.0 ** 60), 1.0e30, 1.5, -2.0, 2.0 ** -20, 2.0 ** -21], device=dev).to(torch.bfloat16)
pos = torch.randint(0, n * k, (n * k // 50,), device=dev, generator=g)
w.view(-1)[pos] = specials[torch.randint(0, specials.numel(), (pos.numel(),), device=dev, generator=g)]
cz = mod._clsk_compress(w)
print(f"adv1 (2% specials): E0={cz['e0']} exc={cz['nexc']} capl S1/r1={mod._clsk_exlist(cz, 1, 1)[1]}", flush=True)
for var, s in [(0, 1), (3, 2), (5, 4), (11, 8)]:
    probe_all(cz, w, var, s, p=0, tag="adv1")
    for m in (1, 9, 32):
        if m <= 2 * mod.CLSK_VARS[var][0] * 8:
            xr = torch.randn((m, k), device=dev).to(torch.bfloat16)
            out = run(cz, var, s, xr, n)
            ref = (xr.double() @ w.double().T)
            fin = torch.isfinite(ref)
            e = float(((out.double() - ref)[fin]).norm() / ref[fin].norm())
            if e > 3e-3:
                fails.append(f"adv1 gemm var{var} S{s} m{m}: {e:.2e}")
# all 65536 bit patterns (inf/nan -> 0), several windows
pat = torch.arange(65536, dtype=torch.int32, device=dev)
pat = torch.where(((pat >> 7) & 0xFF) == 255, 0, pat)
wall = pat.to(torch.int16).view(torch.bfloat16).view(16, 4096).contiguous()
for e0 in (None, 1, 120, 239):
    cz = mod._clsk_compress(wall)
    if e0 is not None:  # force another window: recompress with a skewed histogram
        u = (wall.view(torch.int16).to(torch.int32) & 0xFFFF)
        e = (u >> 7) & 0xFF
        bias = wall.clone()
        sel = (e >= e0) & (e < e0 + 16)
        cz = mod._clsk_compress(torch.where(sel, wall, torch.zeros_like(wall)))  # window found = e0's
        if cz["e0"] != e0 and e0 != 239:
            print(f"  (window search picked E0={cz['e0']} for forced {e0})")
        # rebuild planes for the real all-pattern matrix with that E0 by monkeypatching argmax
        e0f = cz["e0"]
        orig = torch.argmax
        torch.argmax = lambda t, *a, **kw: torch.tensor(e0f - 1)
        try:
            cz = mod._clsk_compress(wall)
        finally:
            torch.argmax = orig
    probe_all(cz, wall.float().to(torch.bfloat16), 0, 1, p=0, tag=f"all65536 E0={cz['e0']} exc={cz['nexc']}")
    probe_all(cz, wall, 5, 4, p=0, tag=f"all65536 E0={cz['e0']}")
# non-finite guard
mod.CLSK_MAX_EXC = 1e-3
wn = W["o"].clone()
wn[3, 5] = float("inf")
assert not mod._clsk_compress(wn)["ok"]
wn = W["o"].clone()
wn[7, 9] = float("nan")
assert not mod._clsk_compress(wn)["ok"]
wx = W["o"].clone()
wx.view(-1)[::500] = 1e-30  # 0.2% exceptions -> over the 1e-3 guard
r = mod._clsk_compress(wx)
assert not r["ok"], r
print("guards ok:", r["why"])
print(f"[test_clsk] {time.time() - t0:.0f}s, {len(fails)} failures")
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
