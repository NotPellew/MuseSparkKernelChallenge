"""Opus review (cz7 F3): losslessness of the lskc format with an INDEPENDENT decoder + end-to-end identity sweeps.

A. For each seed and each of the 4 BF16 layers: _lskc_pack (the shipped packer) -> planes + exception lists; my own
   decoder (common.my_decode_planes / my_apply_exc) reconstructs every element; must equal the original BF16 bits for
   EVERY element, for every (row tile, K split) geometry. Also: list words are col << 16 | BF16 bits (int32, nothing
   wider), storage size vs BF16, what lc keeps.
B. Through the real kernel (_lskc_run): x = one-hot +-2^p rows sweeping EVERY column k -> out[:, n] must be bit-identical
   to bf16(x * W[n, k]) for every (n, k). Frozen entries at their geometry (+ o layer with two configs).
usage: dev/gpurun .venv-judge/bin/python dev/cz7/opus_review/exact_cz7.py [--seeds 5151,1,20261024] [--sweep-seeds 5151,20261024]
"""
import argparse
import time

import torch

import common as cm

GEOS = [(16, 1), (16, 2), (16, 3), (16, 4), (16, 8), (32, 1), (32, 2), (32, 3), (32, 4), (32, 8), (64, 1), (64, 2)]


def part_a(mod, weights, seed, fails):
    for layer in ("qkv_gate", "o", "pooler", "unpooler"):
        w = weights[layer]
        n, k = w.shape
        t0 = time.time()
        lc, why = mod._lskc_pack(w)
        if lc is None:
            fails.append(f"seed {seed} {layer}: not packed ({why})")
            print(f"[A] seed {seed} {layer}: NOT PACKED {why}", flush=True)
            continue
        q = lc["q"]
        orig = cm.bf16_bits(w)
        dec = cm.my_decode_planes(lc["planes"], q, n, k)
        if bool((dec < 0).any()):
            fails.append(f"{layer}: decoder coverage hole")
        e = (orig >> 7) & 0xFF
        inw = (e >= 2 * q) & (e < 2 * q + 16)
        wa = (2 * q) << 7
        in_ok = bool(torch.equal(dec[inw], orig[inw]))
        out_ok = bool((dec[~inw] == wa).all())
        nexc = int((~inw).sum())
        # lc contents: dtypes (nothing at a wider precision than BF16 derived from the weights)
        kinds = {kk: (str(v.dtype), tuple(v.shape)) for kk, v in lc.items() if torch.is_tensor(v)}
        vals_ok = lc["vals"].dtype == torch.bfloat16 and bool(torch.equal(cm.bf16_bits(lc["vals"]), orig[~inw][
            torch.argsort((~inw).nonzero()[:, 0] * k + (~inw).nonzero()[:, 1])])) if nexc else True
        line = (f"[A] seed {seed} {layer:8s} {n}x{k} Q={q} Wa=2^{2 * q - 127} exc {nexc} ({nexc / (n * k):.4%}) "
                f"in-window bits exact {in_ok} | out-of-window -> Wa {out_ok} | lc vals bf16 exact {vals_ok}")
        if not (in_ok and out_ok and vals_ok and nexc == lc["nexc"]):
            fails.append(f"seed {seed} {layer}: plane decode")
        print(line, flush=True)
        print(f"    lc tensors: {kinds}", flush=True)
        for bn, s in GEOS:
            if s > k // 64:
                continue
            ex = mod._lskc_exc(lc, bn, s)
            if ex is None:
                print(f"    geo bn{bn} S{s}: None (a group > {mod.LSKC_CAP_MAX} exceptions) -> plain path", flush=True)
                continue
            ent, off, cap = ex
            eff, probs, st = cm.my_apply_exc(dec, ent, off, cap, n, k, bn, s, q)
            exact = bool(torch.equal(eff, orig))
            nmis = int((eff != orig).sum())
            planes_b = lc["planes"].numel()
            exc_b = ent.numel() * ent.element_size() + off.numel() * off.element_size()
            ratio = (planes_b + exc_b) / (2 * n * k)
            ok = exact and not probs and st["entries"] == nexc
            if not ok:
                fails.append(f"seed {seed} {layer} bn{bn} S{s}: exact {exact} mism {nmis} probs {probs} "
                             f"entries {st['entries']} vs {nexc}")
            print(f"    geo bn{bn:<2d} S{s}: cap {cap:3d} entries {st['entries']} groups {st['groups']} "
                  f"ALL {n * k} elements exact: {exact} ({nmis} mismatches) {probs or ''} | stored {planes_b + exc_b} B "
                  f"= {ratio:.4f} x BF16 ({16 * ratio:.3f} bits/weight)", flush=True)
        print(f"    ({time.time() - t0:.1f}s)", flush=True)
        del dec, orig, lc
        torch.cuda.empty_cache()


def identity_sweep(mod, lc, cfg, w, n):
    """Every weight of W[:n] through the kernel: x rows = s * 2^p * e_col. Returns (#mismatching outputs, #signed-zero
    only, #launches)."""
    var = cfg[0]
    nb, rbw, d = mod.LSKC_VARS[var]
    mt = nb * 8
    k = w.shape[1]
    wf = w[:n].float()
    bad = zs = 0
    launches = 0
    for c0 in range(0, k, mt):
        cols = torch.arange(c0, min(c0 + mt, k), device=w.device)
        m = cols.numel()
        p = 3 + (cols % 5)
        sg = 1 - 2 * ((cols // 5) % 2)
        v = sg.float() * torch.pow(2.0, p.float())
        x = torch.zeros((m, k), device=w.device, dtype=torch.float32)
        x[torch.arange(m, device=w.device), cols] = v
        xb = x.to(torch.bfloat16)
        out = mod._lskc_run(cfg, xb, lc, n)
        launches += 1
        exp = (wf[:, cols].T * v[:, None]).to(torch.bfloat16)
        ob, eb = out.view(torch.int16), exp.view(torch.int16)
        dif = ob != eb
        z = (out == 0) & (exp == 0)
        zs += int((dif & z).sum())
        bad += int((dif & ~z).sum())
    torch.cuda.synchronize()
    return bad, zs, launches


def part_b(mod, weights, seed, fails):
    entries = sorted(mod.LSKC_TABLE.items()) + [(("o", 1), ("lskc", (100, 1, 1, 0))), (("o", 16), ("lskc", (104, 2, 0, 0)))]
    lcs = {}
    for (layer, m), c in entries:
        cfg = c[1]
        w = weights[layer]
        n = mod._n_for(layer, m, w.shape[0])
        if layer not in lcs:
            lcs[layer], why = mod._lskc_pack(w)
            assert lcs[layer] is not None, why
        lc = lcs[layer]
        nb, rbw, d = mod.LSKC_VARS[cfg[0]]
        ex = mod._lskc_exc(lc, rbw * 16, cfg[1])
        if ex is None:
            fails.append(f"B {layer}{m}: geometry None")
            continue
        t0 = time.time()
        bad, zs, nl = identity_sweep(mod, lc, cfg, w, n)
        # random rows (+ judge-style probe rows) at the bucket m and the bucket's smallest m
        i = mod.M_BUCKETS.index(m)
        lo = mod.M_BUCKETS[i - 1] + 1 if i else 1
        errs = []
        for mm in sorted({lo, m}):
            nn = mod._n_for(layer, mm, w.shape[0])
            dat = cm.reference.generate_input(mm, layer, seed=seed + mm, dist="outliers" if mm % 2 else "normal")
            out = mod._lskc_run(cfg, dat["x"], lc, nn)
            ok, msg = cm.reference.check_implementation(dat, out, weights)
            ref = dat["x"].double() @ w[:nn].double().T
            errs.append(f"m{mm} err {float((out.double() - ref).norm() / ref.norm()):.2e} check {'OK' if ok else 'FAIL ' + msg}")
            if not ok:
                fails.append(f"B {layer}{m} m{mm}: {msg}")
        if bad:
            fails.append(f"B seed {seed} {layer}{m} {mod._fmt(c)}: {bad} non-bit-exact outputs")
        print(f"[B] seed {seed} {layer:8s} m{m:<2d} {mod._fmt(c):16s} cap {ex[2]:3d}: identity sweep {nl} launches, "
              f"{n}x{w.shape[1]} weights: {bad} non-bit-exact ({zs} signed-zero only) | {'; '.join(errs)} "
              f"({time.time() - t0:.1f}s)", flush=True)
    del lcs
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="5151,1,20261024")
    ap.add_argument("--sweep-seeds", default="5151,20261024")
    args = ap.parse_args()
    mod = cm.load()
    fails = []
    for seed in [int(s) for s in args.seeds.split(",") if s]:
        weights = cm.reference.generate_weights(seed)
        part_a(mod, weights, seed, fails)
        del weights
        torch.cuda.empty_cache()
    for seed in [int(s) for s in args.sweep_seeds.split(",") if s]:
        weights = cm.reference.generate_weights(seed)
        part_b(mod, weights, seed, fails)
        del weights
        torch.cuda.empty_cache()
    print("EXACT " + ("ALL OK" if not fails else f"{len(fails)} FAIL: " + " | ".join(fails[:10])), flush=True)


if __name__ == "__main__":
    main()
