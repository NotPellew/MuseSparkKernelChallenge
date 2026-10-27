"""Opus pre-submit review (r7 lzk): INDEPENDENT bit-exact checks of the lossless BF16 compression in a candidate.

1. Own decoder (derived from the PTX m16n8k16 A/B fragment layouts + the kernel's x-load code, NOT from _lzk_frag or
   lzk_decode): planes + records -> [N, K] BF16 bits; must equal the original bits for EVERY element.
2. Record sanity: values are BF16 bit patterns (fp32 with low 16 bits zero), CSR rows == record rows, every
   placeholder position listed, no in-window position listed.
3. End to end through the REAL lzk kernel: x = one-hot +-2^p rows sweeping EVERY column k (all K) -> out[:, n] must be
   bit-identical to bf16(x * W[n, k]) for every (n, k): the MMA + patch consume exactly the original BF16 values.
   Done for every frozen table entry (its variant / S / evict at its bucket m) and every variant x S {1, 2}.
4. General rows: rel L2 vs fp64 reference.

usage: dev/gpurun .venv-judge/bin/python dev/r7/opus_review/exact_check.py <cand.py> [--seeds 5151,1,20261024]
       [--quick]  (quick = frozen entries only)
"""
import argparse
import importlib.util
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # dev/r9 -> repo root
sys.path.insert(0, ROOT)
import reference  # noqa: E402  (local test only)

sys.path.insert(0, os.path.join(ROOT, "dev", "r5"))
import mock_libs  # noqa: E402

CAP = 64


def load(path):
    mock_libs.install()
    spec = importlib.util.spec_from_file_location("cand", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def my_decode(enc, n, k):
    """Independent decoder. Returns (bits[N, K] int32 with placeholders, bits with records applied, problems list)."""
    probs = []
    q = enc["q"]
    nrb, nch = n // 16, k // 64
    wz8 = enc["wz"].view(torch.uint8).view(nrb, nch, 3, 32, 16).to(torch.int32)
    lane = torch.arange(32, device=wz8.device)
    g, t = lane >> 2, lane & 3
    out = torch.full((n, k), -1, dtype=torch.int32, device=wz8.device)
    for i in range(4):
        low = wz8[:, :, i >> 1, :, (i & 1) * 8:(i & 1) * 8 + 8]  # [rb, c, lane, e]
        cb = wz8[:, :, 2, :, 4 * i:4 * i + 4]  # [rb, c, lane, b]
        code = torch.cat([cb & 0xF, cb >> 4], dim=-1)  # element e<4: low nibble of byte e; e>=4: high nibble of e-4
        high = ((code >> 3) << 7) | ((code & 7) + q)
        bits = (high << 8) | low  # [rb, c, lane, e]
        for e in range(8):
            reg, h = e >> 1, e & 1
            rows = (torch.arange(nrb, device=wz8.device)[:, None, None] * 16 + g[None, None, :] + 8 * (reg & 1))
            cols = (torch.arange(nch, device=wz8.device)[None, :, None] * 64 + 16 * t[None, None, :] + 4 * i
                    + 2 * (reg >> 1) + h)
            rr = rows.expand(nrb, nch, 32)
            cc = cols.expand(nrb, nch, 32)
            out[rr, cc] = bits[..., e]
    if bool((out < 0).any()):
        probs.append("decoder left holes")
    plh = out.clone()
    rec = enc["rec"].long()
    st = rec[:, 2 * CAP:2 * CAP + 17]
    if bool((st[:, 0] != 0).any()):
        probs.append("CSR start[0] != 0")
    cnt = st[:, 16]
    if bool((st[:, 1:] < st[:, :-1]).any()):
        probs.append("CSR not monotone")
    if int(cnt.max()) > CAP:
        probs.append("count > CAP")
    for rb in torch.nonzero(cnt).flatten().tolist():
        c = int(cnt[rb])
        cr = rec[rb, :c]
        col = cr & 0xFFFF
        rl = (cr >> 16) & 0xFFFF
        val = rec[rb, CAP:CAP + c] & 0xFFFFFFFF
        if enc.get("_bf16_bits"):  # frozen2b format: the slot holds the BF16 bit pattern itself
            if bool((val >> 16).any()):
                probs.append(f"rb{rb}: record value has more than 16 bits")
            val = val << 16
        if bool((val & 0xFFFF).any()):
            probs.append(f"rb{rb}: record value not a BF16 pattern")
        # row of slot s from the CSR starts (what GM1's fix() uses) vs the row in the record (what GM2 uses)
        s = torch.arange(c, device=rec.device)
        rl_csr = (s[:, None] >= st[rb, 1:17][None, :]).sum(-1)
        if not torch.equal(rl_csr, rl):
            probs.append(f"rb{rb}: CSR rows != record rows")
        if bool((rl > 15).any()) or bool((col >= k).any()):
            probs.append(f"rb{rb}: record out of range")
        r = rb * 16 + rl
        if not bool((plh[r, col] == (q << 8)).all()):
            probs.append(f"rb{rb}: record points at a non-placeholder")
        out[r, col] = (val >> 16).to(torch.int32)
        # unused slots must not break the GM1 gather address (col & 0xFFFE < K)
    unused_cols = rec[:, :CAP] & 0xFFFF
    if bool((unused_cols >= k).any()):
        probs.append("a slot column >= K")
    return plh, out, probs


def onehot_sweep(mod, enc, w, layer, m, cfg, scale_seed=0):
    """x one-hot rows sweeping every column; compare out bits to bf16(x*W) for every (n, k)."""
    n_full, k = w.shape
    n = mod._n_for(layer, m, n_full)
    wf = w[:n].float()
    nbad = 0
    first = None
    dev = w.device
    for c0 in range(0, k, m):
        cols = torch.arange(c0, min(c0 + m, k), device=dev)
        mm = m
        x = torch.zeros((mm, k), dtype=torch.float32, device=dev)
        idx = torch.arange(len(cols), device=dev)
        p = (idx + c0 + scale_seed) % 5 + 3
        sg = 1 - 2 * ((idx + c0 // m + scale_seed) % 2)
        x[idx, cols] = sg.float() * torch.pow(2.0, p.float())
        xb = x.to(torch.bfloat16)
        o = mod._lzk_run(cfg, xb, enc, n)
        exp = (wf[:, cols] * (sg.float() * torch.pow(2.0, p.float()))[None, :]).T.to(torch.bfloat16)  # exact
        got = o[:len(cols)]
        same = (got.view(torch.int16) == exp.view(torch.int16)) | ((got == 0) & (exp == 0))
        if not bool(same.all()):
            nb = int((~same).sum())
            nbad += nb
            if first is None:
                bi = (~same).nonzero()[0]
                first = (int(cols[bi[0]]), int(bi[1]), float(got[bi[0], bi[1]]), float(exp[bi[0], bi[1]]))
        if mm > len(cols):  # padded rows must be zero
            if bool((o[len(cols):] != 0).any()):
                nbad += 1
    torch.cuda.synchronize()
    return nbad, first


def gemm_err(mod, enc, w, layer, m, cfg, gen):
    n_full, k = w.shape
    n = mod._n_for(layer, m, n_full)
    worst = 0.0
    for dist in ("normal", "outliers"):
        x = torch.randn((m, k), generator=gen, device=w.device)
        if dist == "outliers":
            idx = torch.randperm(k, generator=gen, device=w.device)[: k // 100]
            x[:, idx] *= 30
        xb = x.to(torch.bfloat16)
        o = mod._lzk_run(cfg, xb, enc, n)
        ref = xb.double() @ w[:n].double().T
        err = float((o.double() - ref).norm() / ref.norm())
        worst = max(worst, err)
        if not bool(torch.isfinite(o).all()):
            worst = float("inf")
    return worst


def check_weights(mod, name, w, layer, cfgs, gen, sweep=True):
    """Full check of one BF16 matrix. Returns number of failures."""
    fails = 0
    t0 = time.time()
    n, k = w.shape
    enc, why = mod._lzk_encode(w)
    if enc is None:
        print(f"  {name}: encoder REJECTED ({why})", flush=True)
        return None
    enc["_bf16_bits"] = "bfbits" in mod._LZK_SRC
    v = mod._lzk_verify(w, enc)
    plh, dec, probs = my_decode(enc, n, k)
    orig = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    exact = torch.equal(dec, orig)
    hi7 = (orig >> 8) & 0x7F
    inw = (hi7 >= enc["q"]) & (hi7 < enc["q"] + 8)
    plh_ok = torch.equal(plh[inw], orig[inw]) and bool((plh[~inw] == (enc["q"] << 8)).all())
    nexc = int((~inw).sum())
    bpw = (enc["wz"].numel() * 4 + enc["rec"].numel() * 4) * 8 / w.numel()
    print(f"  {name}: q={enc['q']} Wa=2^{2 * enc['q'] - 127} exceptions {nexc} ({nexc / w.numel():.4%}) "
          f"max/blk {enc['maxblk']} | own-decode bit-exact ALL {w.numel()} elems: {exact} | in-window planes exact + "
          f"placeholders: {plh_ok} | _lzk_verify: {v or 'OK'} | {bpw:.3f} bits/w | probs: {probs or 'none'}",
          flush=True)
    if not exact or not plh_ok or probs or v:
        fails += 1
    for (m, cfg, tag) in cfgs:
        if not mod._lzk_ok(m, mod._n_for(layer, m, n), k, cfg):
            print(f"    {tag} m{m} {cfg}: not _lzk_ok, skipped", flush=True)
            continue
        if sweep:
            nb, first = onehot_sweep(mod, enc, w, layer, m, cfg, scale_seed=m)
        else:
            nb, first = 0, None
        err = gemm_err(mod, enc, w, layer, m, cfg, gen)
        ok = nb == 0 and err < 5e-3
        fails += 0 if ok else 1
        print(f"    {tag} m{m} var{cfg[0]} S{cfg[1]} ev{cfg[2]}: one-hot sweep over all {k} columns x "
              f"{mod._n_for(layer, m, n)} rows: {nb} non-bit-exact {first or ''} | rand rel err {err:.2e} "
              f"{'OK' if ok else 'FAIL'}", flush=True)
    print(f"  {name}: {time.time() - t0:.1f}s", flush=True)
    return fails


def frozen_cfgs(mod, layer):
    return [(m, c[1], "frozen") for (l, m), c in mod.LZK_TABLE.items() if l == layer]


def all_cfgs(mod, layer):
    out = frozen_cfgs(mod, layer)
    for var, (nb, rbw, d, gm) in mod.LZK_VARS.items():
        m = 8 * nb * 2 if nb < 4 else 32
        m = min(m, 16 if nb == 1 else 32)
        for s in (1, 2):
            out.append((m, (var, s, s - 1, 0), "var"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--seeds", default="5151,1,20261024")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    mod = load(args.cand)
    mod._set_smem_caps()
    assert mod._lzk_build() is not None, mod._LZK_ERR
    gen = torch.Generator(device="cuda").manual_seed(77)
    total = 0
    for si, seed in enumerate(int(s) for s in args.seeds.split(",")):
        weights = reference.generate_weights(seed)
        print(f"=== weights seed {seed}", flush=True)
        for layer in ("qkv_gate", "o", "pooler", "unpooler"):
            cf = frozen_cfgs(mod, layer) if (args.quick or si > 0) else all_cfgs(mod, layer)
            f = check_weights(mod, f"{layer}", weights[layer], layer, cf, gen)
            if f is None:
                total += 1
            else:
                total += f
        del weights
        torch.cuda.empty_cache()
    print(f"EXACT_CHECK {'ALL OK' if total == 0 else f'{total} FAILURES'}", flush=True)
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
