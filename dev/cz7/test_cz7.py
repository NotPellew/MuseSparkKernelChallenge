"""Local unit tests for lskc (compressed lsk): packing guard, bit-exact decode through the kernel (identity sweeps on
the real generator weights and an adversarial matrix), every compressed variant x S x m vs FP64 / plain lsk, probe
rows, exception-column probes, CUDA-graph replay.  usage: gpurun python test_cz7.py <cand.py> [--quick]"""
import importlib.util
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import reference  # noqa: E402

quick = "--quick" in sys.argv
spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
dev = "cuda"
mod._set_smem_caps()
mod.LSK_ONE_PER_SM = mod.WS_ONE_PER_SM
t0 = time.time()
assert mod._lsk_build() is not None, mod._LSK_ERR
print(f"build {time.time() - t0:.1f}s")
W = reference.generate_weights(reference.WEIGHTS_SEED)
fails = []


def fail(msg):
    fails.append(msg)
    print("  FAIL", msg, flush=True)


state = {"lp": {}, "lc": {}, "table": {}, "prec_alt": {}}
for l in mod.LSKC_LAYERS:
    state[l] = W[l]
    state["lp"][l] = mod._lsk_pack(W[l])
    t = time.time()
    lc, why = mod._lskc_pack(W[l])
    assert lc is not None, (l, why)
    state["lc"][l] = lc
    print(f"pack {l}: Q={lc['q']} exc {lc['nexc']} ({lc['nexc'] / (lc['n'] * lc['k']):.4%}) "
          f"planes {lc['planes'].numel() / 2**20:.1f} MB vs {W[l].numel() * 2 / 2**20:.1f} MB, {time.time() - t:.2f}s")

# ---- guard: non-finite / too many exceptions / shape -> plain
w = W["o"].clone()
w[5, 7] = float("inf")
assert mod._lskc_pack(w)[0] is None and "non-finite" in mod._lskc_pack(w)[1]
w = W["o"].clone()
w[3, 9] = float("nan")
assert mod._lskc_pack(w)[0] is None
w = (torch.randn(256, 1024, device=dev) * torch.exp2(torch.randint(-60, 20, (256, 1024), device=dev).float())).bfloat16()
r = mod._lskc_pack(w)
assert r[0] is None and "exceptions" in r[1], r[1]
print("guard ok:", r[1])

def geom(l, cfg, st):  # exception lists fit (the sweep's co-residency filter is a speed heuristic: skipped here)
    return mod._lskc_exc(st["lc"][l], mod.LSKC_VARS[cfg[0]][1] * 16, cfg[1]) is not None


# ---- every compressed variant x S x m on every layer vs FP64, plain lsk at the same geometry, probes, exc probes
gen = torch.Generator(device=dev).manual_seed(1)
ms = (1, 3, 8, 9, 16, 17, 32) if not quick else (1, 8, 16, 32)
n_ok = n_skip = 0
n_diff_tot = [0]
for l in mod.LSKC_LAYERS:
    for m in ms:
        n = reference.out_features(l, m)
        k = W[l].shape[1]
        for var, (nb, rbw, d) in mod.LSKC_VARS.items():
            if not (nb * 8 * mod.LSK_MAX_ROWS >= m and nb * 8 < 4 * max(m, 8)):
                continue
            for s in ((1, 2, 3, 4, 6, 8) if not quick else (1, 3, 4, 6)):
                c = ("lskc", (var, s, s % 2, 0))
                if not (mod._lskc_ok(m, n, k, c[1]) and geom(l, c[1], state)):
                    n_skip += 1
                    continue
                try:
                    e = mod._lskc_check(c, l, m, n, state, W, gen)
                except RuntimeError as ex:
                    if "cuda error 1" not in str(ex):
                        raise
                    n_skip += 1  # smem / cluster size beyond this GPU's limits (the plain twin fails alike)
                    continue
                if e:
                    fail(f"{l} m{m} {mod._fmt(c)}: {e}")
                    continue
                # compressed == plain lsk at the same geometry up to FP32 summation order of the exception terms
                n_ok += 1
                if var - 100 not in mod.LSK_VARS:
                    continue
                x = mod._synthetic_x(m, k, gen, dev)
                oc = mod._run(c, l, x, n, state).float()
                op = mod._run(("lsk", (var - 100, s, s % 2, 0)), l, x, n, state).float()
                # only outputs with an exception term may differ, by at most 1 BF16 ulp (FP32 summation order)
                ndiff = int((oc != op).sum())
                ulp = torch.exp2(torch.floor(torch.log2(op.abs().clamp(min=1e-30))) - 7)
                big = int(((oc - op).abs() > torch.maximum(ulp, 1e-5 * op.pow(2).mean().sqrt())).sum())
                if big:
                    fail(f"{l} m{m} {mod._fmt(c)} vs plain: {big} outputs > 1 ulp apart ({ndiff} differ)")
                n_diff_tot[0] += ndiff
    print(f"variants {l}: ok so far {n_ok}, skipped (geometry/occupancy) {n_skip}, 1-ulp diffs vs plain {n_diff_tot[0]}", flush=True)


# ---- identity sweep: every weight of a layer through the kernel, bit-exact (x = 8 * e_col rows)
def identity_sweep(l, c, wmat, st, m=32):
    n, k = wmat.shape
    bad = 0
    for c0 in range(0, k, m):
        cols = torch.arange(c0, min(c0 + m, k), device=dev)
        x = torch.zeros((len(cols), k), device=dev, dtype=torch.bfloat16)
        x[torch.arange(len(cols), device=dev), cols] = 8.0
        o = mod._run(c, l, x, n, st)
        want = (8.0 * wmat[:, cols].float().T).to(torch.bfloat16)
        bad += int((o.float() != want.float()).sum())  # -0 vs +0 compares equal (a -0 weight patches to +0)
    torch.cuda.synchronize()
    return bad


for l, c in (("o", ("lskc", (105, 2, 1, 0))), ("unpooler", ("lskc", (105, 1, 0, 0))), ("qkv_gate", ("lskc", (108, 4, 1, 0))),
             ("pooler", ("lskc", (105, 4, 0, 0)))):
    if quick and l in ("qkv_gate", "pooler"):
        continue
    n = W[l].shape[0] if l != "unpooler" else 1024
    assert geom(l, c[1], state)
    t = time.time()
    bad = identity_sweep(l, c, W[l][:n], state)
    print(f"identity {l} {mod._fmt(c)} n={n}: {bad} mismatching weights ({time.time() - t:.1f}s)", flush=True)
    if bad:
        fail(f"identity {l}: {bad}")

# ---- adversarial matrix: every in-window bit pattern + +-0, subnormals, tiny / huge normals as exceptions
g2 = torch.Generator(device="cpu").manual_seed(7)
N, K, Q = 2048, 2048, 54
expw = torch.randint(2 * Q, 2 * Q + 16, (N, K), generator=g2)
bits = (torch.randint(0, 2, (N, K), generator=g2) << 15) | (expw << 7) | torch.randint(0, 128, (N, K), generator=g2)
allw = torch.arange(1 << 16)
inw = ((allw >> 7) & 255 >= 2 * Q) & ((allw >> 7) & 255 < 2 * Q + 16)
bits.view(-1)[: int(inw.sum())] = allw[inw]  # every in-window pattern at least once
exc_pool = allw[~inw & (((allw >> 7) & 255) != 255)]  # every finite out-of-window pattern
ne = int(0.015 * N * K)
pos = torch.randperm(N * K, generator=g2)[:ne]
bits.view(-1)[pos] = exc_pool[torch.randint(0, len(exc_pool), (ne,), generator=g2)]
bits.view(-1)[pos[: len(exc_pool)]] = exc_pool  # each finite exception pattern at least once (+-0, subnormals, ...)
wadv = bits.to(torch.int16).view(torch.bfloat16).to(dev)
old = mod.LSKC_EXC_MAX
mod.LSKC_EXC_MAX = 0.05
lc, why = mod._lskc_pack(wadv)
mod.LSKC_EXC_MAX = old
assert lc is not None, why
print(f"adversarial: Q={lc['q']} exc {lc['nexc']} ({lc['nexc'] / (N * K):.3%})")
st2 = {"adv": wadv, "lc": {"adv": lc}, "lp": {"adv": mod._lsk_pack(wadv)}}
for c in (("lskc", (105, 4, 1, 0)), ("lskc", (100, 8, 0, 0)), ("lskc", (103, 8, 1, 0)), ("lskc", (108, 8, 1, 0)),
          ("lskc", (101, 4, 0, 0))):
    ex = mod._lskc_exc(lc, mod.LSKC_VARS[c[1][0]][1] * 16, c[1][1])
    if ex is None:
        print(f"  adversarial {mod._fmt(c)}: geometry not usable (cap {None if ex is None else ex[2]})")
        continue
    m = 8 * mod.LSKC_VARS[c[1][0]][0]
    bad = identity_sweep("adv", c, wadv, st2, m=m)
    xr = torch.randn((m, K), generator=torch.Generator(device=dev).manual_seed(3), device=dev).bfloat16()
    o = mod._run(c, "adv", xr, N, st2).double()
    ref = xr.double() @ wadv.double().T
    op = mod._run(("lsk", (c[1][0] - 100,) + c[1][1:]), "adv", xr, N, st2).double()
    msk = ref.abs() < 1e30  # huge adversarial weights overflow BF16 outputs (both paths alike)
    err = float((o - ref)[msk].norm() / ref[msk].norm())
    errp = float((op - ref)[msk].norm() / ref[msk].norm())
    fin = int(((torch.isfinite(o) != torch.isfinite(op)) & msk).sum())  # outputs beyond FP32 range may differ
    print(f"  adversarial {mod._fmt(c)} cap {ex[2]}: identity mismatches {bad}, rel err {err:.2e} (plain lsk {errp:.2e}),"
          f" finiteness differs {fin}")
    if bad or fin or not err < max(5e-3, 1.5 * errp):
        fail(f"adversarial {mod._fmt(c)} bad {bad} err {err:.1e}")

# ---- CUDA graph capture + replay with fresh inputs
for l, m, c in (("pooler", 1, ("lskc", (100, 2, 1, 0))), ("qkv_gate", 16, ("lskc", (104, 2, 0, 0))),
                ("unpooler", 8, ("lskc", (100, 4, 1, 0))), ("pooler", 32, ("lskc", (105, 1, 1, 0)))):
    n = reference.out_features(l, m)
    assert geom(l, c[1], state)
    x = torch.randn((m, W[l].shape[1]), device=dev).bfloat16()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod._run(c, l, x, n, state)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        go = mod._run(c, l, x, n, state)
    for it in range(3):
        x.copy_(torch.randn((m, W[l].shape[1]), device=dev).bfloat16())
        g.replay()
        torch.cuda.synchronize()
        eo = mod._run(c, l, x, n, state)
        if not torch.equal(go, eo):
            fail(f"graph {l} m{m} {mod._fmt(c)} replay != eager")
print(f"graph ok")
print("ALL OK" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
