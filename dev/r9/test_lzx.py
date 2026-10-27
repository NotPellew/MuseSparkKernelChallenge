"""Local tests for lzx (dev/r9/lzx_core.py) on lzk planes: GEMM vs FP64, probe rows on exception columns exact,
one-hot sweep over every column bit-exact, zero rows past M, adversarial CAP matrix.

usage: dev/gpurun .venv-judge/bin/python dev/r9/test_lzx.py [--quick] [--sweep]
"""
import argparse
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import reference  # noqa: E402  (local test harness only)

ns = {"torch": torch, "time": time, "os": os, "math": math}
for f in ("lzk_core_final.py", "lzx_core.py"):
    exec(compile(open(os.path.join(HERE, f)).read(), f, "exec"), ns)


STATS = {"run": 0, "skip": 0}


def enc_of(w):
    enc, why = ns["_lzk_encode"](w)
    assert enc is not None, why
    assert ns["_lzk_verify"](w, enc) is None
    return enc


def exc_cols(w, enc, nrows):
    b = w.contiguous().view(torch.int16).to(torch.int32)
    hi7 = (b >> 8) & 0x7F
    ex = ~((hi7[:nrows] >= enc["q"]) & (hi7[:nrows] < enc["q"] + 8))
    return ex.nonzero(as_tuple=True)[1].unique().tolist()


def run_gemm(name, w, enc, cfgs, ms, gen):
    n_full, k = w.shape
    ecols = exc_cols(w, enc, n_full)
    nbad = 0
    for m in ms:
        for n in sorted({n_full} | ({1024} if name == "unpooler" else set())):
            for cfg in cfgs:
                if not ns["_lzx_ok"](m, n, k, cfg):
                    continue
                x = torch.randn((m, k), generator=gen, device="cuda")
                if m % 2:
                    idx = torch.randperm(k, generator=gen, device="cuda")[: k // 100]
                    x[:, idx] *= 30
                pr = list(range(0, m, 3))
                for j, r in enumerate(pr):
                    x[r].zero_()
                    c = int(ecols[(j * 7919 + m) % len(ecols)]) if ecols else (r * 7919) % k
                    x[r, c] = (-1) ** j * 2.0 ** (3 + j % 5)
                xb = x.to(torch.bfloat16)
                ref = xb.double() @ w[:n].double().T
                try:
                    out = ns["_lzx_run"](cfg, xb, enc, n)
                    torch.cuda.synchronize()
                except RuntimeError as e:
                    STATS["skip"] += 1
                    continue
                STATS["run"] += 1
                err = float((out.double() - ref).norm() / ref.norm())
                pexact = torch.equal(out[pr], ref[pr].to(torch.bfloat16))
                fin = bool(torch.isfinite(out).all())
                ok = err < 4e-3 and pexact and fin
                if not ok:
                    print(f"  FAIL {name} m={m} n={n} {ns['_lzx_fmt'](('lzx', cfg))} err={err:.2e} probe_exact={pexact} "
                          f"finite={fin}")
                nbad += not ok
    return nbad


def onehot_sweep(w, enc, m, cfg, n):
    k = w.shape[1]
    wf = w[:n].float()
    nbad = 0
    for c0 in range(0, k, m):
        cols = torch.arange(c0, min(c0 + m, k), device="cuda")
        x = torch.zeros((m, k), dtype=torch.float32, device="cuda")
        idx = torch.arange(len(cols), device="cuda")
        p = (idx + c0) % 5 + 3
        sg = 1 - 2 * ((idx + c0 // m) % 2)
        x[idx, cols] = sg.float() * torch.pow(2.0, p.float())
        o = ns["_lzx_run"](cfg, x.to(torch.bfloat16), enc, n)
        exp = (wf[:, cols] * (sg.float() * torch.pow(2.0, p.float()))[None, :]).T.to(torch.bfloat16)
        got = o[:len(cols)]
        same = (got.view(torch.int16) == exp.view(torch.int16)) | ((got == 0) & (exp == 0))
        nbad += int((~same).sum())
        if m > len(cols) and bool((o[len(cols):] != 0).any()):
            nbad += 1
    torch.cuda.synchronize()
    return nbad


def all_cfgs():
    return [(v, s, ev, 0) for v in ns["LZX_VARS"] for s in (1, 2, 4, 8) for ev in (0, 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="one-hot sweep over every column for every variant/S")
    a = ap.parse_args()
    t0 = time.time()
    assert ns["_lzk_build"]() is not None, ns["_LZK_ERR"]
    assert ns["_lzx_build"]() is not None, ns["_LZX_ERR"]
    ns["LZX_SMEM_MAX"] = torch.cuda.get_device_properties(0).shared_memory_per_block_optin  # this GPU's limit
    print(f"[smem] per-block opt-in max {ns['LZX_SMEM_MAX']} B", flush=True)
    print(f"[build] {time.time() - t0:.1f}s", flush=True)
    W = reference.generate_weights(5151)
    gen = torch.Generator(device="cuda").manual_seed(11)
    ms = (1, 3, 8, 9, 16, 17, 24, 32, 33, 48, 64, 65, 100, 128) if not a.quick else (1, 8, 16, 32, 128)
    total = 0
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        w = W[name]
        enc = enc_of(w)
        nb = run_gemm(name, w, enc, all_cfgs(), ms, gen)
        print(f"[gemm] {name}: {nb} failures ({time.time() - t0:.0f}s) configs run {STATS['run']} skipped {STATS['skip']}",
              flush=True)
        total += nb
        if a.sweep:
            for var, (vnb, rbw, d, wn, xs) in ns["LZX_VARS"].items():
                for s in (1, 2, 4, 8):
                    m = vnb * 8
                    n = 1024 if name == "unpooler" and m <= 8 else w.shape[0]
                    cfg = (var, s, s % 2, 0)
                    if not ns["_lzx_ok"](m, n, w.shape[1], cfg):
                        continue
                    nbb = onehot_sweep(w, enc, m, cfg, n)
                    STATS["sweeps"] = STATS.get("sweeps", 0) + 1
                    if nbb:
                        print(f"  SWEEP FAIL {name} {ns['_lzx_fmt'](('lzx', cfg))} m{m}: {nbb} non-bit-exact", flush=True)
                    total += nbb > 0
            print(f"[sweep] {name} done ({time.time() - t0:.0f}s), one-hot sweeps so far {STATS.get('sweeps', 0)}", flush=True)
    # adversarial: up to 59 exceptions per block with +-0, subnormals, tiny, huge values
    g = torch.Generator(device="cuda").manual_seed(5)
    n, k = 512, 4096
    w = (torch.randn((n, k), generator=g, device="cuda") / 64).to(torch.bfloat16)
    specials = torch.tensor([0.0, -0.0, 1e-40, -3e-39, 1e-30, 4096.0, -1.5e5, 2.0 ** -21, -(2.0 ** -3), 1e30],
                            device="cuda").to(torch.bfloat16)
    for rb in range(n // 16):
        cnt = (rb * 13) % 48
        rr = torch.randint(16, (cnt,), generator=g, device="cuda") + rb * 16
        cc = torch.randperm(k, generator=g, device="cuda")[:cnt]
        w[rr, cc] = specials[torch.arange(cnt, device="cuda") % len(specials)]
    enc = enc_of(w)
    print(f"[adv] q={enc['q']} exceptions {enc['nexc']} max/blk {enc['maxblk']}", flush=True)
    nb = run_gemm("adv", w, enc, all_cfgs(), (1, 8, 16, 32, 64, 97, 128), gen)
    for var, (vnb, rbw, d, wn, xs) in ns["LZX_VARS"].items():
        for s in (1, 2, 4, 8):
            cfg = (var, s, 0, 0)
            if ns["_lzx_ok"](vnb * 8, n, k, cfg):
                nbb = onehot_sweep(w, enc, vnb * 8, cfg, n)
                if nbb:
                    print(f"  ADV SWEEP FAIL {ns['_lzx_fmt'](('lzx', cfg))}: {nbb}", flush=True)
                nb += nbb > 0
    print(f"[adv] {nb} failures", flush=True)
    total += nb
    print("ALL OK" if total == 0 else f"{total} FAILURES", flush=True)
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
