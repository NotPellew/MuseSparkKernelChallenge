"""Local tests for lzk (dev/r7/lzk_core.py): bit-exact decode, exception records, GEMM correctness, probe rows.

usage: dev/gpurun .venv-judge/bin/python dev/r7/test_lzk.py [--quick] [--perf]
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
CORE = os.environ.get("LZK_CORE", "lzk_core.py")
exec(compile(open(os.path.join(HERE, CORE)).read(), CORE, "exec"), ns)
Z = type("Z", (), {})()
for k_, v_ in ns.items():
    setattr(Z, k_, v_)


def lsk_pack(w):
    n, k = w.shape
    v = w.contiguous().view(n // 16, 2, 8, k // 64, 4, 4, 2, 2)
    return v.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous().view(n // 16, k // 64, 4, 32, 8)


def decode_planes(enc, n, k):
    dec = torch.empty((n // 16, k // 64, 4, 32, 8), dtype=torch.bfloat16, device="cuda")
    err = ns["_LZK"].lzk_decode_launch(enc["wz"].data_ptr(), dec.data_ptr(), (n // 16) * (k // 64), enc["q4"],
                                       torch.cuda.current_stream().cuda_stream)
    assert err == 0, err
    torch.cuda.synchronize()
    return dec


def test_patterns():
    """every BF16 bit pattern, every window q: in-window patterns decode bit-exactly, out-of-window -> Wa bits."""
    pat = torch.arange(65536, dtype=torch.int32, device="cuda")
    pat = pat[torch.randperm(65536, device="cuda", generator=torch.Generator(device="cuda").manual_seed(3))]
    pat = torch.where(pat >= 32768, pat - 65536, pat).to(torch.int16)
    w = pat.view(64, 1024).view(torch.bfloat16)
    covered = torch.zeros(65536, dtype=torch.bool, device="cuda")
    for q in range(0, 120):
        enc, why = ns["_lzk_encode"](w, q=q, max_rate=1.0, planes_only=True)
        assert enc is not None, why
        dec = decode_planes(enc, 64, 1024)
        b = w.view(torch.int16)
        hi7 = (b.to(torch.int32) >> 8) & 0x7F
        inw = (hi7 >= q) & (hi7 < q + 8)
        exp = lsk_pack(torch.where(inw, b, torch.tensor(q << 8, dtype=torch.int16, device="cuda")))
        assert torch.equal(dec.view(torch.int16), exp), f"pattern decode mismatch at q={q}"
        covered[(b.to(torch.int32) & 0xFFFF)[inw].long()] = True
    print(f"[patterns] all 120 windows bit-exact; patterns decoded in some window: {int(covered.sum())}/65536 "
          f"(missing = exponent 0xFF / 0xFE pairs only: {sorted(set(((~covered).nonzero().flatten() >> 7 & 0xFF).tolist()))})")


SKIPS = set()


def ref64(x, w):
    return x.double() @ w.double().T


def check_gemm(name, w, enc, ms, cfgs, probes_exc=True, verbose=False):
    n_full, k = w.shape
    nbad = 0
    rows_exc = None
    if enc["nexc"]:
        b = w.view(torch.int16).to(torch.int32)
        hi7 = (b >> 8) & 0x7F
        inw = (hi7 >= enc["q"]) & (hi7 < enc["q"] + 8)
        er, ec = (~inw).nonzero(as_tuple=True)
        rows_exc = (er, ec)
    gen = torch.Generator(device="cuda").manual_seed(11)
    for m in ms:
        n = 1024 if (name == "unpooler" and m <= 8) else n_full
        x = torch.randn((m, k), generator=gen, device="cuda")
        # probe rows: one power-of-two entry, at exception columns where possible
        pr = list(range(0, m, 3))
        for j, r in enumerate(pr):
            x[r].zero_()
            if rows_exc is not None and len(rows_exc[1]):
                sel = (rows_exc[0] < n).nonzero().flatten()
                c = int(rows_exc[1][sel[(j * 7919) % len(sel)]]) if len(sel) else (r * 31) % k
            else:
                c = (r * 7919) % k
            x[r, c] = (-1) ** j * 2.0 ** (3 + j % 5)
        x = x.to(torch.bfloat16)
        ref = ref64(x, w[:n])
        for cfg in cfgs:
            if not ns["_lzk_ok"](m, n, k, cfg):
                continue
            try:
                out = ns["_lzk_run"](cfg, x, enc, n)
                torch.cuda.synchronize()
            except RuntimeError as e:
                if "cuda error 1" in str(e):  # smem request above this GPU's per-block limit
                    SKIPS.add(cfg[0])
                    continue
                raise
            err = float((out.double() - ref).norm() / ref.norm())
            pexact = torch.equal(out[pr], ref[pr].to(torch.bfloat16))
            fin = bool(torch.isfinite(out).all())
            # all rows: bf16 rounding of the (fp32-accumulated) exact result
            ok = err < 4e-3 and pexact and fin
            if not ok or verbose:
                print(f"  {'FAIL' if not ok else 'ok'} {name} m={m} n={n} {ns['_lzk_fmt'](('lzk', cfg))} err={err:.2e} "
                      f"probe_exact={pexact} finite={fin}")
            nbad += not ok
    return nbad


def all_cfgs(n, k, m=None):
    out = []
    for var in ns["LZK_VARS"]:
        for s in (1, 2, 4, 8):
            for ev in (0, 1):
                out.append((var, s, ev, 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--perf", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    assert ns["_lzk_build"]() is not None, ns["_LZK_ERR"]
    print(f"[build] {time.time() - t0:.1f}s")
    test_patterns()
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    total_bad = 0
    encs = {}
    for layer in ("qkv_gate", "o", "pooler", "unpooler"):
        w = weights[layer]
        t1 = time.time()
        enc, why = ns["_lzk_encode"](w)
        assert enc is not None, why
        ns.get("_lzk_build_events", lambda w_, e_: e_)(w, enc)
        v = ns["_lzk_verify"](w, enc)
        torch.cuda.synchronize()
        print(f"[real] {layer} {tuple(w.shape)} q={enc['q']} window exp [{2 * enc['q']}, {2 * enc['q'] + 16}) "
              f"exceptions {enc['nexc']} ({enc['nexc'] / w.numel() * 100:.4f}%) max/blk {enc['maxblk']} "
              f"bytes {enc['wz'].numel() * 4 / 2**20:.2f} MB (plain {w.numel() * 2 / 2**20:.2f}) "
              f"verify={'OK' if v is None else v} ({time.time() - t1:.2f}s)")
        assert v is None
        encs[layer] = enc
    ms = [1, 2, 8, 9, 16, 17, 32] if args.quick else [1, 2, 3, 5, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32]
    for layer in ("qkv_gate", "o", "pooler", "unpooler"):
        w = weights[layer]
        cfgs = all_cfgs(*w.shape)
        if args.quick:
            cfgs = [c for c in cfgs if c[2] == 0 and c[1] in (1, 2, 8)]
        nb = check_gemm(layer, w, encs[layer], ms, cfgs)
        print(f"[gemm] {layer}: {nb} failures")
        total_bad += nb
    # adversarial: many exceptions (near the cap), zeros, -0, subnormals, huge, spread
    g = torch.Generator(device="cuda").manual_seed(5)
    n, k = 512, 4096
    w = (torch.randn((n, k), generator=g, device="cuda") / 64).to(torch.bfloat16)
    wb = w.view(torch.int16)
    for rbk in range(n // 16):
        cnt = (rbk * 13) % (ns["LZK_CAP"] + 1)  # 0..CAP exceptions per 16-row block
        rr = torch.randint(16, (cnt,), generator=g, device="cuda") + rbk * 16
        cc = torch.randint(k, (cnt,), generator=g, device="cuda")
        kind = torch.randint(6, (cnt,), generator=g, device="cuda")
        vals = torch.stack([torch.zeros_like(cc, dtype=torch.float32), -torch.zeros_like(cc, dtype=torch.float32),
                            torch.full_like(cc, 1e-39, dtype=torch.float32), torch.full_like(cc, -3e-20, dtype=torch.float32),
                            torch.full_like(cc, 4096.0, dtype=torch.float32), torch.full_like(cc, -1.5e5, dtype=torch.float32)])
        v = vals.gather(0, kind[None, :])[0].to(torch.bfloat16)
        w[rr, cc] = v
    enc, why = ns["_lzk_encode"](w)
    if enc is not None:
        ns.get("_lzk_build_events", lambda w_, e_: e_)(w, enc)
        print(f"[adv] event lists built for {sorted(enc.get('ev', {}))}")
    if enc is None:
        print(f"[adv] cap matrix fell back: {why}")
    else:
        v = ns["_lzk_verify"](w, enc)
        print(f"[adv] cap matrix: q={enc['q']} exceptions {enc['nexc']} max/blk {enc['maxblk']} verify={v}")
        assert v is None
        nb = check_gemm("adv", w, enc, [1, 8, 9, 16, 32], all_cfgs(n, k) if not args.quick else
                        [c for c in all_cfgs(n, k) if c[2] == 0])
        print(f"[gemm] adv: {nb} failures")
        total_bad += nb
    # guard: > CAP in a block, non-finite, too many exceptions -> fallback
    w2 = w.clone()
    w2[:16, :40] = 0
    print("[guard] >CAP block:", ns["_lzk_encode"](w2)[1])
    w3 = w.clone()
    w3[5, 7] = float("inf")
    print("[guard] inf:", ns["_lzk_encode"](w3)[1])
    w4 = w.clone()
    w4[5, 7] = float("nan")
    print("[guard] nan:", ns["_lzk_encode"](w4)[1])
    w5 = (torch.randn((n, k), generator=g, device="cuda") * torch.exp(4 * torch.randn((n, k), generator=g, device="cuda"))).to(torch.bfloat16)
    print("[guard] wide spread:", ns["_lzk_encode"](w5)[1])
    print(f"[skip] variants with configs above this GPU's smem limit: {sorted(SKIPS)}")
    print("ALL OK" if total_bad == 0 else f"{total_bad} FAILURES")
    if args.perf:
        perf(weights, encs)


def perf(weights, encs):
    """local (sm_120) eager timing, only to sanity-check; judge timing decides."""
    for layer, m in (("pooler", 1), ("qkv_gate", 1), ("pooler", 16), ("pooler", 32)):
        w = weights[layer]
        x = torch.randn((m, w.shape[1]), device="cuda").to(torch.bfloat16)
        for cfg in ((0, 2, 1, 0), (1, 2, 1, 0), (2, 1, 1, 0), (4, 2, 1, 0), (7, 1, 1, 0), (8, 1, 1, 0)):
            if not ns["_lzk_ok"](m, w.shape[0], w.shape[1], cfg):
                continue
            f = lambda: ns["_lzk_run"](cfg, x, encs[layer], w.shape[0])
            for _ in range(3):
                f()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                f()
            st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            fl = torch.empty(128 * 2**20, dtype=torch.float32, device="cuda")
            ts = []
            for _ in range(20):
                fl.sum()
                st.record()
                g.replay()
                en.record()
                torch.cuda.synchronize()
                ts.append(st.elapsed_time(en) * 1e3)
            print(f"[perf] {layer} m{m} {ns['_lzk_fmt'](('lzk', cfg))}: {sorted(ts)[10]:.1f} us")


if __name__ == "__main__":
    main()
