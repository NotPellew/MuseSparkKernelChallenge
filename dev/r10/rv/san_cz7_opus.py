"""Opus review (cz7 F3): small lskc launches for compute-sanitizer (memcheck / racecheck / synccheck / initcheck).
Every frozen table entry (variant, S, evict) at m = 1, bucket-lo, bucket m on a 256 x 2048 matrix with ~20 exceptions
per 16-row block and 240 in rows 64-95 (+-0, subnormals, min normal, 2Q-1 / 2Q+16, 4096, tiny), outputs checked:
probe rows on exception columns bit-exact, random rows vs FP64."""
import torch

import common as cm

mod = cm.load()
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(11)
n, k = 256, 2048
w = (torch.randn((n, k), generator=g, device=dev) / k ** 0.5).to(torch.bfloat16)
q = mod._lskc_pack(w)[0]["q"]
pats = [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x0DA2, 0x2B80, ((2 * q - 1) << 7) | 0x31,
        0x8000 | ((2 * q + 16) << 7) | 0x05, 0x4580, 0xC580]
g2 = torch.Generator().manual_seed(4)
pos = set()
for rb in range(n // 16):
    want = 120 if rb in (4, 5) else 20
    cnt = 0
    while cnt < want:
        r = rb * 16 + int(torch.randint(16, (1,), generator=g2))
        c = int(torch.randint(k, (1,), generator=g2))
        if (r, c) not in pos:
            pos.add((r, c))
            cnt += 1
            if cnt < want and c + 1 < k and (r, c + 1) not in pos:
                pos.add((r, c + 1))
                cnt += 1
for i, (r, c) in enumerate(sorted(pos)):
    b = pats[i % len(pats)]
    w.view(torch.int16)[r, c] = b - 65536 if b >= 32768 else b
mod.LSKC_EXC_MAX = 1.0  # kernel stress: rate guard lifted (the cap per group is still enforced)
lc, why = mod._lskc_pack(w)
assert lc is not None, why
print(f"[san] matrix {n}x{k} Q={lc['q']} exceptions {lc['nexc']}", flush=True)
fails = 0
for (layer, m), c in sorted(mod.LSKC_TABLE.items()):
    cfg = c[1]
    nb, rbw, d = mod.LSKC_VARS[cfg[0]]
    ex = mod._lskc_exc(lc, rbw * 16, cfg[1])
    assert ex is not None
    i = mod.M_BUCKETS.index(m)
    lo = mod.M_BUCKETS[i - 1] + 1 if i else 1
    for mm in sorted({1, lo, m}):
        x = torch.randn((mm, k), generator=g, device=dev)
        ecols = sorted({c for (r, c) in pos})
        pr = []
        for row in range(0, mm, 2):
            col = ecols[(row * 37 + m) % len(ecols)]
            x[row].zero_()
            x[row, col] = (-1) ** row * 2.0 ** (3 + row % 5)
            pr.append((row, col))
        xb = x.to(torch.bfloat16)
        o = mod._lskc_run(cfg, xb, lc, n)
        torch.cuda.synchronize()
        ref = xb.double() @ w.double().T
        rows_r = [r for r in range(mm) if r % 2]
        err = float((o[rows_r].double() - ref[rows_r]).norm() / ref[rows_r].norm()) if rows_r else 0.0
        pb = 0
        for row, col in pr:
            e_ = (w[:, col].float() * float(x[row, col])).to(torch.bfloat16)
            d_ = (o[row].view(torch.int16) != e_.view(torch.int16)) & ~((o[row] == 0) & (e_ == 0))
            pb += int(d_.any())
        ok = err < 5e-3 and pb == 0
        fails += not ok
        print(f"[san] {layer[:3]}{m} var{cfg[0]} S{cfg[1]} ev{cfg[2]} cap {ex[2]} m={mm}: rel err {err:.1e} "
              f"exc-col probe rows bad {pb}/{len(pr)} {'OK' if ok else 'FAIL'}", flush=True)
print(f"SAN_RUN {'ALL OK' if fails == 0 else f'{fails} FAIL'}", flush=True)
