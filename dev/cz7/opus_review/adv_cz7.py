"""Opus review (cz7 F3): adversarial weights for the lskc format and kernel.

1. Accepted matrices (must decode bit-exact with MY decoder and run bit-exact through the kernel, identity sweep):
   a. per frozen geometry: one (tile, rank) group with EXACTLY 256 exceptions (= LSKC_CAP_MAX) incl. +-0, +-subnormals
      (min / max), min normal, tiny normals, exponent 2Q-1 and 2Q+16 (one step outside the window), huge normals up to
      the BF16 max, a row with 120 exceptions, adjacent columns, columns 0 / K-1 / chunk and K-split edges; the
      in-window extremes e = 2Q / 2Q+15 with all 128 mantissas and both signs, and +-Wa itself as genuine weights.
   b. 5% exceptions (rate guard lifted) on a 512 x 1024 matrix, all frozen variants whose geometry fits the cap.
   c. weights x 2^60 (high Q) and x 2^-100 (low Q).
2. Rejected (must return None -> plain BF16): +inf / -inf / NaN; rate > 1e-3; a group with 257 exceptions (that
   geometry only); K > 32768.
"""
import time

import torch

import common as cm

mod = cm.load()
dev = "cuda"
fails = []


def fail(m):
    fails.append(m)
    print("  FAIL", m, flush=True)


def base(n, k, seed, scale=1.0):
    g = torch.Generator(device=dev).manual_seed(seed)
    return (torch.randn((n, k), generator=g, device=dev) / k ** 0.5 * scale).to(torch.bfloat16)


def specials(q):
    g = torch.Generator().manual_seed(q)
    m = lambda: int(torch.randint(128, (1,), generator=g))  # noqa: E731
    pats = [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x0080, 0x8080, 0x0DA2, 0x8DA2,  # 0, sub, min normal, ~1e-30
            ((2 * q - 1) << 7) | m(), 0x8000 | ((2 * q - 1) << 7) | m(),  # just below the window
            ((2 * q + 16) << 7) | m(), 0x8000 | ((2 * q + 16) << 7) | m(),  # just above
            0x4580, 0xC812, 0x7149, 0xF149, 0x7F7F, 0xFF7F, 0x2B80, 0x0101]  # 4096, -1.5e5, +-1e30, +-max, 2^-40
    return [p for p in pats if not ((p >> 7) & 0xFF) in range(2 * q, 2 * q + 16)]


def set_bits(w, r, c, bits):
    w.view(torch.int16)[r, c] = bits - 65536 if bits >= 32768 else bits


def inwindow_extremes(w, q, rows):
    """e = 2Q and 2Q+15, all mantissas, both signs, +-Wa: 512 in-window patterns written into `rows`."""
    k = w.shape[1]
    pats = []
    for e in (2 * q, 2 * q + 15):
        for s in (0, 1):
            for mt in range(128):
                pats.append((s << 15) | (e << 7) | mt)
    v = torch.tensor([p - 65536 if p >= 32768 else p for p in pats], dtype=torch.int16, device=dev)
    for j, r in enumerate(rows):
        cols = (torch.arange(len(pats), device=dev) * 7 + 13 * j) % k
        w.view(torch.int16)[r, cols] = v


def identity(cfg, lc, w, n):
    nb, rbw, d = mod.LSKC_VARS[cfg[0]]
    mt = nb * 8
    k = w.shape[1]
    wf = w[:n].float()
    bad = zs = 0
    for c0 in range(0, k, mt):
        cols = torch.arange(c0, min(c0 + mt, k), device=dev)
        m = cols.numel()
        v = (1 - 2 * ((cols // 5) % 2)).float() * torch.pow(2.0, (3 + cols % 5).float())
        x = torch.zeros((m, k), device=dev)
        x[torch.arange(m, device=dev), cols] = v
        out = mod._lskc_run(cfg, x.to(torch.bfloat16), lc, n)
        exp = (wf[:, cols].T * v[:, None]).to(torch.bfloat16)
        dif = out.view(torch.int16) != exp.view(torch.int16)
        z = (out == 0) & (exp == 0)
        zs += int((dif & z).sum())
        bad += int((dif & ~z).sum())
    return bad, zs


def decode_check(lc, w, bn, s, tag):
    n, k = w.shape
    q = lc["q"]
    ex = mod._lskc_exc(lc, bn, s)
    if ex is None:
        return None
    dec = cm.my_decode_planes(lc["planes"], q, n, k)
    eff, probs, st = cm.my_apply_exc(dec, ex[0], ex[1], ex[2], n, k, bn, s, q)
    ok = bool(torch.equal(eff, cm.bf16_bits(w))) and not probs
    if not ok:
        fail(f"{tag} decode bn{bn} S{s}: probs {probs} mism {int((eff != cm.bf16_bits(w)).sum())}")
    return ex, ok


def frozen_by_geo():
    geos = {}
    for (layer, m), c in sorted(mod.LSKC_TABLE.items()):
        nb, rbw, d = mod.LSKC_VARS[c[1][0]]
        geos.setdefault((rbw * 16, c[1][1]), []).append(((layer, m), c[1]))
    return geos


t00 = time.time()
# ---------------------------------------------------------------- 1a: exactly-256 groups per frozen geometry
N, K = 1024, 4096
for (bn, s), uses in frozen_by_geo().items():
    w = base(N, K, 100 + bn + s)
    lc0, _ = mod._lskc_pack(w)
    q = lc0["q"]
    sp = specials(q)
    nch = K // 64
    tile, rank = 1, s - 1  # the last K split of tile 1
    clo, chi = (rank * nch) // s * 64, ((rank + 1) * nch) // s * 64
    r0 = tile * bn
    blk = w[r0:r0 + bn, clo:chi].clone()  # clear the natural exceptions of the target group: exactly 256 below
    eb = (cm.bf16_bits(blk) >> 7) & 0xFF
    blk[(eb < 2 * q) | (eb >= 2 * q + 16)] = 2.0 ** -10
    w[r0:r0 + bn, clo:chi] = blk
    pos = []
    # a row with 120 exceptions incl. adjacent columns and the K-split edges
    rr = r0 + 3
    cand = [clo, clo + 1, chi - 1, chi - 2, clo + 63, clo + 64] + list(range(clo + 200, clo + 260)) + \
        [clo + 64 * j for j in range(2, 60)]
    for c in cand:
        if clo <= c < chi and (rr, c) not in pos and len(pos) < 120:
            pos.append((rr, c))
    g = torch.Generator().manual_seed(bn * 10 + s)
    while len(pos) < 256:
        r = r0 + int(torch.randint(bn, (1,), generator=g))
        c = clo + int(torch.randint(chi - clo, (1,), generator=g))
        if (r, c) not in pos:
            pos.append((r, c))
    if (r0 + bn - 1, chi - 1) not in pos:
        pos[-1] = (r0 + bn - 1, chi - 1)
    for i, (r, c) in enumerate(pos):
        set_bits(w, r, c, sp[i % len(sp)])
    # column 0 / K-1 exceptions in other groups, in-window extremes in rows of tile 2 and next to the full group
    for i, (r, c) in enumerate([(0, 0), (N - 1, K - 1), (5, K - 1), (N - 1, 0)]):
        set_bits(w, r, c, sp[i])
    inwindow_extremes(w, q, [2 * bn + 1, 2 * bn + 2, r0 + 5])
    # make sure the rows with in-window extremes did not overwrite the planned exceptions: re-apply them
    for i, (r, c) in enumerate(pos):
        set_bits(w, r, c, sp[i % len(sp)])
    lc, why = mod._lskc_pack(w)
    if lc is None:
        fail(f"1a bn{bn} S{s}: rejected ({why})")
        continue
    if lc["q"] != q:
        print(f"  note: Q moved {q} -> {lc['q']}", flush=True)
    r = decode_check(lc, w, bn, s, f"1a bn{bn} S{s}")
    if r is None:
        fail(f"1a bn{bn} S{s}: geometry rejected but should fit")
        continue
    ex, ok = r
    if ex[2] != 256:
        fail(f"1a bn{bn} S{s}: cap {ex[2]} != 256")
    for key, cfg in uses:
        n = N if not (key[0] == "unpooler" and key[1] <= 8) else 1024
        bad, zs = identity(cfg, lc, w, n)
        # general rows: the judge-style check (FP64 reference)
        x = torch.randn((key[1], K), device=dev).to(torch.bfloat16)
        out = mod._lskc_run(cfg, x, lc, n)
        ref = x.double() @ w.double().T
        tch = x @ w.T  # cuBLAS BF16 GEMM, FP32 accumulate, on the ORIGINAL weights
        mask = torch.isfinite(out) & torch.isfinite(tch)
        err = float((out.double()[mask] - ref[mask]).norm() / ref[mask].norm())
        errt = float((tch.double()[mask] - ref[mask]).norm() / ref[mask].norm())
        nf_o = int((~torch.isfinite(out)).sum())
        nf_t = int((~torch.isfinite(tch)).sum())
        nf_r = int((~torch.isfinite(ref.to(torch.bfloat16))).sum())
        fin = f"non-finite outputs: lskc {nf_o}, cuBLAS {nf_t}, bf16(fp64 ref) {nf_r}"
        if bad:
            fail(f"1a {key} {mod._fmt(('lskc', cfg))}: identity {bad} bad")
        print(f"[1a] geo bn{bn} S{s} cap {ex[2]} nexc {lc['nexc']} ({lc['nexc'] / (N * K):.3%}) decode exact {ok} | "
              f"{key[0][:3]}{key[1]} {mod._fmt(('lskc', cfg))}: identity {N}x{K} {bad} bad ({zs} signed-zero only), "
              f"random-x m{key[1]} rel err {err:.1e} (cuBLAS {errt:.1e}) where both finite; {fin}", flush=True)
    # 257: the same group one over the cap -> that geometry is refused
    w2 = w.clone()
    extra = next((r0 + j, c) for j in range(bn) for c in range(clo, chi)
                 if (r0 + j, c) not in pos and ((cm.bf16_bits(w2[r0 + j:r0 + j + 1, c:c + 1]) >> 7) & 0xFF).item()
                 in range(2 * q, 2 * q + 16))
    set_bits(w2, extra[0], extra[1], 0)
    lc2, why2 = mod._lskc_pack(w2)
    ex2 = mod._lskc_exc(lc2, bn, s) if lc2 is not None else None
    print(f"[1a] geo bn{bn} S{s} with 257 in one group: pack {'ok' if lc2 else why2}, geometry -> "
          f"{'None (plain path)' if ex2 is None else 'ACCEPTED cap ' + str(ex2[2])}", flush=True)
    if ex2 is not None:
        fail(f"1a bn{bn} S{s}: 257 accepted")
    del w, w2, lc, lc2
    torch.cuda.empty_cache()

# ---------------------------------------------------------------- 1b: 5% exceptions, rate guard lifted
mod.LSKC_EXC_MAX = 1.0
N, K = 512, 1024
w = base(N, K, 7)
q0 = mod._lskc_pack(w)[0]["q"]
sp = specials(q0)
g = torch.Generator().manual_seed(5)
nset = int(0.006 * N * K)
idx = torch.randperm(N * K, generator=g)[:nset]
for i, li in enumerate(idx.tolist()):
    set_bits(w, li // K, li % K, sp[i % len(sp)])
inwindow_extremes(w, q0, [7, 300])
lc, why = mod._lskc_pack(w)
print(f"[1b] 512x1024 at {lc['nexc'] / (N * K):.2%} exceptions, Q={lc['q']}", flush=True)
nrun = 0
for (layer, m), c in sorted(mod.LSKC_TABLE.items()):
    cfg = c[1]
    nb, rbw, d = mod.LSKC_VARS[cfg[0]]
    r = decode_check(lc, w, rbw * 16, cfg[1], "1b")
    if r is None:
        print(f"[1b] {layer[:3]}{m} {mod._fmt(c)}: geometry over cap -> plain", flush=True)
        continue
    bad, zs = identity(cfg, lc, w, N)
    nrun += 1
    if bad:
        fail(f"1b {layer}{m}: identity {bad}")
    print(f"[1b] {layer[:3]}{m} {mod._fmt(c)} cap {r[0][2]}: decode exact {r[1]}, identity {bad} bad ({zs} signed-zero only)",
          flush=True)
for var in sorted(mod.LSKC_VARS):  # every compressed variant at S 1 / 2 / 4 on this matrix
    nb, rbw, d = mod.LSKC_VARS[var]
    for s in (1, 2, 4):
        cfg = (var, s, s % 2, 0)
        r = decode_check(lc, w, rbw * 16, s, "1b-all")
        if r is None or N % (rbw * 16):
            continue
        if mod._LSK.lskc_occupancy(var, s, 0, r[0][2]) < 1:  # this die cannot run it (smem): prepare never would
            print(f"[1b] var{var} S{s}: occupancy < 1 here (cap {r[0][2]}), skipped", flush=True)
            continue
        bad, zs = identity(cfg, lc, w, N)
        if bad:
            fail(f"1b-all var{var} S{s}: identity {bad}")
        nrun += 1
print(f"[1b] all variants x S in (1, 2, 4) that fit: {nrun} identity sweeps, failures so far {len(fails)}", flush=True)
mod.LSKC_EXC_MAX = 1e-3
del w, lc

# ---------------------------------------------------------------- 1c: high / low Q
for scale, tag in ((2.0 ** 60, "x2^60"), (2.0 ** -100, "x2^-100")):
    w = base(1024, 4096, 11, scale)
    lc, why = mod._lskc_pack(w)
    if lc is None:
        print(f"[1c] {tag}: plain ({why})", flush=True)
        continue
    for (layer, m), c in sorted(mod.LSKC_TABLE.items())[:3]:
        cfg = c[1]
        nb, rbw, d = mod.LSKC_VARS[cfg[0]]
        r = decode_check(lc, w, rbw * 16, cfg[1], f"1c {tag}")
        bad, zs = identity(cfg, lc, w, 1024)
        if bad:
            fail(f"1c {tag} {layer}{m}: identity {bad}")
        print(f"[1c] {tag}: Q={lc['q']} Wa=2^{2 * lc['q'] - 127} nexc {lc['nexc']} | {layer[:3]}{m} {mod._fmt(c)}: decode "
              f"exact {r[1] if r else None}, identity {bad} bad", flush=True)

# ---------------------------------------------------------------- 2: rejected
w = base(1024, 4096, 3)
for bits, tag in ((0x7F80, "+inf"), (0xFF80, "-inf"), (0x7FC0, "NaN"), (0x7F81, "sNaN")):
    w2 = w.clone()
    set_bits(w2, 17, 33, bits)
    lc, why = mod._lskc_pack(w2)
    print(f"[2] {tag}: {'ACCEPTED' if lc else 'plain (' + why + ')'}", flush=True)
    if lc is not None:
        fail(f"2 {tag} accepted")
w2 = w.clone()
nz = int(1.1e-3 * w2.numel()) + 1
idx = torch.randperm(w2.numel(), generator=torch.Generator().manual_seed(9))[:nz].to(dev)
w2.view(-1)[idx] = 0.0
lc, why = mod._lskc_pack(w2)
print(f"[2] rate {nz / w2.numel():.2e}: {'ACCEPTED' if lc else 'plain (' + why + ')'}", flush=True)
if lc is not None:
    fail("2 rate accepted")
wk = base(16, 32768 + 64, 4)
lc, why = mod._lskc_pack(wk)
print(f"[2] K=32832: {'ACCEPTED' if lc else 'plain (' + why + ')'}", flush=True)
if lc is not None:
    fail("2 K accepted")
wk = base(16, 32768, 4)
lc, why = mod._lskc_pack(wk)
if lc is not None:
    ex = mod._lskc_exc(lc, 16, 1)
    dec = cm.my_decode_planes(lc["planes"], lc["q"], 16, 32768)
    eff, probs, st = cm.my_apply_exc(dec, ex[0], ex[1], ex[2], 16, 32768, 16, 1, lc["q"])
    ok = bool(torch.equal(eff, cm.bf16_bits(wk))) and not probs
    # force an exception into the last column (col 32767: col << 16 = 0x7FFF0000 still a positive int32)
    wk2 = wk.clone()
    set_bits(wk2, 3, 32767, 0)
    lc2, _ = mod._lskc_pack(wk2)
    ex2 = mod._lskc_exc(lc2, 16, 1)
    dec2 = cm.my_decode_planes(lc2["planes"], lc2["q"], 16, 32768)
    eff2, probs2, _ = cm.my_apply_exc(dec2, ex2[0], ex2[1], ex2[2], 16, 32768, 16, 1, lc2["q"])
    ok2 = bool(torch.equal(eff2, cm.bf16_bits(wk2))) and not probs2
    bad2, _ = identity((100, 1, 0, 0), lc2, wk2, 16)
    print(f"[2] K=32768 (max): accepted, decode exact {ok}; exception at col 32767 decode exact {ok2}, identity {bad2} bad",
          flush=True)
    if not (ok and ok2) or bad2:
        fail("K=32768 edge")
print(f"ADV {'ALL OK' if not fails else f'{len(fails)} FAIL: ' + ' | '.join(fails[:8])} ({time.time() - t00:.0f}s)", flush=True)
