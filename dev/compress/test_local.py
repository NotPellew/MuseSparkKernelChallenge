"""LOCAL correctness tests for the compression prototype (measurement only; imports reference.py, which is fine
for local test code only).

  flock /tmp/okc_gpu.lock .venv-judge/bin/python dev/compress/test_local.py [--quick]

1. Real bf16_proj weights (reference.generate_weights(WEIGHTS_SEED)): encode -> decode (asm, pure Triton; BK 256
   and 128) bit-identical to the original (torch.equal on the int16 view); stats.
2. Adversarial weights: wide exponent spread incl. subnormals, +-0, +-inf, NaN payloads, huge values, many zeros.
3. GEMM: the 9 judge tests' BF16 (layer, m) via reference.check_implementation + nearby m (1..40, 64) on all
   4 layers, plus probe rows on exception columns, for the fused and the separate patch.
"""
import argparse
import importlib.util
import math
import os
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "dev", "h200_lab"))
import reference  # noqa: E402  (local test only)


def load_lab():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab_exp.py")
    spec = importlib.util.spec_from_file_location("lab_exp", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


L = load_lab()

# local (sm_120, 101 KB smem) configs: same tiling as the H200 table, fewer stages
def local_cfg(layer, m):
    c = L.INC[(layer, m if m in L.MS else (1 if m <= 1 else 8 if m <= 8 else 16 if m <= 16 else 32))]
    bn, bm, bk, split, nw, ns, ev, _ = c
    bm = 16 if m <= 16 else 32 if m <= 32 else 64
    return (bn, bm, bk, split, nw, 2, ev)


def bit_exact(enc, w, dec):
    d = L.decode_matrix(enc, dec)
    return torch.equal(d.view(torch.int16), w.view(torch.int16))


def test_real():
    W = reference.generate_weights(reference.WEIGHTS_SEED)
    ok_all = True
    for layer in L.LAYERS:
        w = W[layer]
        n, k = w.shape
        h = L.exp_hist(w)
        t0 = time.time()
        enc = L.encode(w, 256)
        t_enc = time.time() - t0
        r = [bit_exact(enc, w, 1), bit_exact(enc, w, 2)]
        enc128 = L.encode(w, 128)
        r += [bit_exact(enc128, w, 1), bit_exact(enc128, w, 2)]
        ok_all &= all(r)
        nexc = enc["rows"].numel()
        top16 = L.best_window(h, 16)
        in16 = int(h[top16:top16 + 16].sum())
        print(f"real {layer}: H={L.entropy_bits(h):.3f} bits(exp) win15={enc['base']}..{enc['base'] + 14} "
              f"top16={top16}..{top16 + 15} out16={n * k - in16} out15={enc['n_out']} patched={nexc} "
              f"({100 * nexc / (n * k):.4f}%) zeros={int(h[0])} enc={t_enc * 1e3:.0f}ms exact={r}")
    return ok_all, W


def adversarial():
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(3)
    out = {}
    n, k = 256, 1024
    # 1: wide spread: randn * 2^U(-140, 100) -> zeros, subnormals, tiny, huge, inf by overflow
    a = torch.randn((n, k), generator=g, device=dev) * torch.exp2(torch.randint(-140, 100, (n, k), generator=g,
                                                                                device=dev).float())
    out["wide"] = a.to(torch.bfloat16)
    # 2: special values sprinkled into a normal matrix: +-0, +-inf, NaN payloads, subnormals, max
    b = (torch.randn((n, k), generator=g, device=dev) / 32).to(torch.bfloat16)
    bi = b.view(torch.int16)
    idx = torch.randint(0, n * k, (4000,), generator=g, device=dev)
    specials = torch.tensor([0x0000, -0x8000, 0x7F80, -0x0080, 0x7FC0, 0x7F81, -0x003F, 0x0001, -0x7FFF,
                             0x7F7F, 0x0080, 0x007F], dtype=torch.int16, device=dev)
    bi.view(-1)[idx] = specials[torch.arange(4000, device=dev) % specials.numel()]
    out["special"] = b
    # 3: half zeros (+0 / -0)
    c = (torch.randn((n, k), generator=g, device=dev) / 32).to(torch.bfloat16)
    z = torch.rand((n, k), generator=g, device=dev) < 0.5
    c[z] = 0.0
    c.view(torch.int16)[z & (torch.rand((n, k), generator=g, device=dev) < 0.5)] = -0x8000
    out["zeros"] = c
    # 4: every bf16 bit pattern exactly once (65536 = 64 x 1024)
    d = torch.arange(-32768, 32768, dtype=torch.int32, device=dev).to(torch.int16).view(64, 1024)
    out["allbits"] = d.view(torch.bfloat16)
    # 5: exponent window at the top (huge but finite)
    e = (torch.randn((n, k), generator=g, device=dev) * 2.0 ** 120).to(torch.bfloat16)
    out["top"] = e
    ok = True
    for name, w in out.items():
        for bk in (256, 128):
            enc = L.encode(w, bk)
            r = (bit_exact(enc, w, 1), bit_exact(enc, w, 2))
            ok &= all(r)
            if bk == 256:
                print(f"adv {name}: base={enc['base']} patched={enc['rows'].numel()} out={enc['n_out']} "
                      f"exact(asm,tri)={r}", end="")
            else:
                print(f" bk128={r}")
    return ok


def test_gemm(W, quick=False):
    dev = "cuda"
    ctx = L.Ctx(dev)
    ok = True
    # the 9 judge tests (BF16 ones) via reference.check_implementation
    tests = [(1, "qkv_gate", "normal"), (7, "pooler", "normal"), (33, "o", "normal"), (130, "unpooler", "normal"),
             (5, "unpooler", "normal"), (512, "qkv_gate", "outliers"), (1000, "unpooler", "outliers")]
    nearby = [] if quick else [(m, layer, d) for layer in L.LAYERS for m in (1, 2, 3, 4, 8, 9, 15, 16, 17, 24, 31,
                                                                            32, 40, 64) for d in ("normal",)]
    encs = {}
    for i, (m, layer, dist) in enumerate(tests + nearby):
        w = W[layer]
        data = reference.generate_input(m, layer, seed=1000 + i, dist=dist)
        n = data["config"]["n"]
        cfg = local_cfg(layer, m)
        bk = cfg[2]
        if (layer, bk) not in encs:
            encs[(layer, bk)] = L.encode(w, bk)
        enc = encs[(layer, bk)]
        seg = L.segments(enc, n, cfg[0], cfg[3], bk)
        pseg = L.segments(enc, n, cfg[0], 1, bk)
        res = []
        for patch in (1, 2):
            out = L.run_comp(data["x"], enc, n, cfg, seg, ctx, patch=patch, dec=1, pseg=pseg)
            torch.cuda.synchronize()
            good, msg = reference.check_implementation(data, out, W)
            res.append(good)
            if not good:
                print(f"  FAIL {layer} m{m} {dist} patch{patch} cfg={cfg}: {msg}")
        # extra: probe row on an exception column (patch path must reproduce the weight column exactly)
        x = data["x"].clone()
        col = int(enc["cols"][enc["rows"] < n][0])
        x[0].zero_()
        x[0, col] = -64.0
        want = (x[0, col].float() * w[:n, col].float()).to(torch.bfloat16)
        for patch in (1, 2):
            out = L.run_comp(x, enc, n, cfg, seg, ctx, patch=patch, dec=1, pseg=pseg)
            torch.cuda.synchronize()
            pe = torch.equal(out[0].view(torch.int16), want.view(torch.int16))
            res.append(pe)
            if not pe:
                print(f"  PROBE FAIL {layer} m{m} patch{patch}")
        ok &= all(res)
        if i < len(tests):
            print(f"judge-test {layer} m{m} {dist} n{n} cfg={cfg} ecap={seg['cap']}/{pseg['cap']} ok={res}")
    print(f"gemm: {len(tests)} judge tests + {len(nearby)} nearby, all ok={ok}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ok1, W = test_real()
    ok2 = adversarial()
    ok3 = test_gemm(W, quick=a.quick)
    print(f"ALL real_exact={ok1} adversarial_exact={ok2} gemm={ok3}")


if __name__ == "__main__":
    main()
