"""Local tests for zg (compressed swap-AB wgmma GEMM; on sm_120 the mma.sync emulation): encode/verify on the real
generator weights, every variant x S x m vs FP64, probe rows on exception columns bit-exact, identity sweeps (every
weight of a layer through the kernel), an adversarial matrix, error flag, CUDA-graph replay.
usage: gpurun python test_zg.py [--quick] [--zg zg.py]"""
import argparse
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import reference  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--zg", default=os.path.join(HERE, "zg.py"))
ap.add_argument("--seed", type=int, default=reference.WEIGHTS_SEED)
ap.add_argument("--san", action="store_true", help="small sanitizer workload only")
a = ap.parse_args()
ns = {"torch": torch, "time": time, "os": os, "math": math}
exec(compile(open(a.zg).read(), a.zg, "exec"), ns)
if a.san:  # sanitizers slow everything ~100x: the production 0.27 s mbarrier timeout would fire and garble outputs
    assert "1ll << 29" in ns["_ZG_SRC"]
    ns["_ZG_SRC"] = ns["_ZG_SRC"].replace("1ll << 29", "1ll << 42")
t0 = time.time()
assert ns["_zg_build"]() is not None, ns["_ZG_ERR"]
print(f"[build] {time.time() - t0:.1f}s", flush=True)
ZG_VARS = ns["ZG_VARS"]
dev = "cuda"
state = {"zg_err": torch.zeros(4, dtype=torch.int32, device=dev)}
fails = []


def fail(msg):
    fails.append(msg)
    print("  FAIL", msg, flush=True)


def run(cfg, x, enc, n):
    var, s, st, ev = cfg
    nt, rw, ncw, d, cn = ZG_VARS[var]
    if ns["_zg_geo"](enc, 64 * rw * ncw, s) is None:
        return None
    return ns["_zg_run"](cfg, x, enc, n, state)


def xprobe(m, k, gen, cols):
    x = torch.randn((m, k), generator=gen, device=dev)
    pr = list(range(0, m, 3))
    for j, r in enumerate(pr):
        x[r].zero_()
        c = int(cols[(j * 7919) % len(cols)]) if len(cols) else (r * 7919) % k
        x[r, c] = (-1) ** j * 2.0 ** (3 + j % 5)
    return x.to(torch.bfloat16), pr


def check(cfg, w, enc, m, gen, tag):
    n, k = w.shape
    x, pr = xprobe(m, k, gen, enc["cols"].tolist()[:256])
    o = run(cfg, x, enc, n)
    if o is None:
        return "geometry"
    torch.cuda.synchronize()
    if int(state["zg_err"].max()):
        state["zg_err"].zero_()
        return "error flag"
    ref = x.double() @ w.double().T
    if not bool(torch.isfinite(o).all()):
        return "non-finite"
    err = float((o.double() - ref).norm() / ref.norm())
    if not err < 5e-3:
        return f"err {err:.2e}"
    if not torch.equal(o[pr], ref[pr].to(torch.bfloat16)):
        bad = int((o[pr] != ref[pr].to(torch.bfloat16)).sum())
        return f"probe rows {bad} mismatches"
    return ""


W = reference.generate_weights(a.seed)
layers = ("unpooler", "pooler", "qkv_gate", "o") if not a.san else ()
encs = {}
for l in layers:
    t = time.time()
    enc, why = ns["_zg_encode"](W[l])
    assert enc is not None, (l, why)
    v = ns["_zg_verify"](W[l], enc)
    print(f"[enc] {l} q={enc['q']} exc {enc['nexc']} verify={v or 'OK'} ({time.time() - t:.2f}s)", flush=True)
    if v:
        fail(f"verify {l}: {v}")
    encs[l] = enc

# guard
w = W["o"].clone() if not a.san else None
if a.san:
    W = {"o": W["o"]}
w = W["o"].clone()
w[3, 5] = float("inf")
assert ns["_zg_encode"](w)[0] is None
w = (W["o"].float() * 2.0 ** 30).to(torch.bfloat16)
r = ns["_zg_encode"](w)
assert r[0] is None and "window" in r[1], r[1]
print("[guard] ok", flush=True)

gen = torch.Generator(device=dev).manual_seed(5)
ms = (128, 1, 65, 100, 127) if not a.quick else (128, 77)
if a.san:
    ms = (128, 33)
n_ok = 0
for l in layers:
    w = W[l]
    n, k = w.shape
    for var in ZG_VARS:
        for s in ((1, 2, 3, 4) if not a.quick else (1, 2)):
            for st in ((4, 2, 8) if not a.san else (3,)):
                for m in ms:
                    cfg = (var, s, st, (s + st) & 1)
                    if not ns["_zg_ok"](m, n, k, cfg):
                        continue
                    try:
                        e = check(cfg, w, encs[l], m, gen, l)
                    except RuntimeError as ex:
                        e = f"launch {str(ex)[-60:]}"
                        if "error 20" in str(ex):  # dynamic smem above this GPU's per-block limit (sm_120: 99 KB)
                            torch.cuda.synchronize()
                            continue
                    if e == "geometry":
                        continue
                    if e:
                        fail(f"{l} m{m} {ns['_zg_fmt'](('zg', cfg))}: {e}")
                    else:
                        n_ok += 1
    print(f"[gemm] {l}: {n_ok} configs ok so far", flush=True)
    if a.san:
        break


def identity(cfg, w, enc, m=128):
    n, k = w.shape
    bad = 0
    for c0 in range(0, k, m):
        cols = torch.arange(c0, min(c0 + m, k), device=dev)
        x = torch.zeros((len(cols), k), device=dev, dtype=torch.bfloat16)
        x[torch.arange(len(cols), device=dev), cols] = 8.0
        o = run(cfg, x, enc, n)
        want = (8.0 * w[:, cols].float().T).to(torch.bfloat16)
        bad += int((o.float() != want.float()).sum())
    torch.cuda.synchronize()
    return bad


if not a.san:
    for l, cfg in (("o", (0, 2, 3, 1)), ("unpooler", (2, 1, 2, 0)), ("pooler", (1, 2, 2, 1)), ("qkv_gate", (0, 3, 3, 0)),
                   ("unpooler", (4, 1, 2, 0)), ("o", (5, 2, 2, 1)), ("qkv_gate", (4, 3, 2, 1))):
        if a.quick and l == "pooler":
            continue
        t = time.time()
        bad = identity(cfg, W[l], encs[l])
        print(f"[identity] {l} {ns['_zg_fmt'](('zg', cfg))}: {bad} non-bit-exact of {W[l].numel()} ({time.time() - t:.1f}s)",
              flush=True)
        if bad:
            fail(f"identity {l}")

# adversarial: many exceptions incl. +-0, subnormals, huge / tiny normals, window edges
g2 = torch.Generator(device=dev).manual_seed(9)
N, K = 512, 2048
wadv = (torch.randn((N, K), generator=g2, device=dev) / 45).to(torch.bfloat16)
q = ns["_zg_encode"](wadv)[0]["q"]
pats = [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x0DA2, 0x2B80, ((2 * q - 1) << 7) | 0x31,
        0x8000 | ((2 * q + 16) << 7) | 0x05, 0x4580, 0xC580, 0x3F80]
gc = torch.Generator().manual_seed(4)
pos = set()
while len(pos) < 900:
    rr = int(torch.randint(N, (1,), generator=gc))
    cc = int(torch.randint(K, (1,), generator=gc))
    if rr < 64 or len(pos) % 3:
        pos.add((rr, cc))
wv = wadv.view(torch.int16)
for i, (rr, cc) in enumerate(sorted(pos)):
    b = pats[i % len(pats)]
    wv[rr, cc] = b - 65536 if b >= 32768 else b
old = ns["ZG_MAX_RATE"]
ns["ZG_MAX_RATE"] = 0.01
enc, why = ns["_zg_encode"](wadv)
ns["ZG_MAX_RATE"] = old
assert enc is not None, why
v = ns["_zg_verify"](wadv, enc)
print(f"[adv] {N}x{K} q={enc['q']} exceptions {enc['nexc']} verify={v or 'OK'}", flush=True)
if v:
    fail("adv verify")
for cfg in ((0, 1, 3, 0), (2, 2, 2, 1), (1, 4, 2, 0), (2, 1, 2, 1), (4, 2, 2, 0), (5, 1, 2, 1)):
    if ns["_zg_geo"](enc, 64 * ZG_VARS[cfg[0]][1] * ZG_VARS[cfg[0]][2], cfg[1]) is None:
        print(f"  adv {cfg}: geometry over cap", flush=True)
        continue
    bad = identity(cfg, wadv, enc)
    xr = torch.randn((128, K), generator=g2, device=dev).bfloat16()
    o = run(cfg, xr, enc, N).double()
    ref = xr.double() @ wadv.double().T
    msk = ref.abs() < 1e30
    err = float((o - ref)[msk].norm() / ref[msk].norm())
    print(f"  adv {ns['_zg_fmt'](('zg', cfg))} cap {enc['geo'][(64 * ZG_VARS[cfg[0]][1] * ZG_VARS[cfg[0]][2], cfg[1])][1]}: "
          f"identity mismatches {bad}, rel err {err:.2e}", flush=True)
    if bad or not err < 5e-3:
        fail(f"adv {cfg}")

# graph replay with fresh inputs
if not a.san:
    l = "unpooler"
    w = W[l]
    cfg = (2, 2, 2, 1)
    x = torch.randn((128, w.shape[1]), device=dev).bfloat16()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run(cfg, x, encs[l], w.shape[0])
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        go = run(cfg, x, encs[l], w.shape[0])
    for it in range(3):
        x.copy_(torch.randn((128, w.shape[1]), device=dev).bfloat16())
        g.replay()
        torch.cuda.synchronize()
        eo = run(cfg, x, encs[l], w.shape[0])
        if not torch.equal(go, eo):
            fail("graph replay != eager")
    print("[graph] ok", flush=True)
print("ZG ALL OK" if not fails else f"ZG {len(fails)} FAILED")
sys.exit(1 if fails else 0)
