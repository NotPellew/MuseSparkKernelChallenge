"""Opus review: small lzk launches for compute-sanitizer (memcheck / racecheck / synccheck): every frozen table entry
(variant, S, evict) at m = 1, bucket-lo, bucket m, on a 256 x 2048 matrix with 40-64 exceptions per 16-row block
(adjacent columns, +-0, subnormals, huge), outputs checked against exact one-hot / fp64 references."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_check as ec  # noqa: E402


def main():
    mod = ec.load(sys.argv[1])
    mod._set_smem_caps()
    assert mod._lzk_build() is not None
    gen = torch.Generator(device="cuda").manual_seed(11)
    n, k = 256, 2048
    w0 = torch.randn((n, k), generator=gen, device="cuda") / 90.5
    w = (torch.sign(w0) * w0.abs().clamp(2.0 ** -18, 2.0 ** -4)).to(torch.bfloat16)  # only injected exceptions
    g2 = torch.Generator().manual_seed(4)
    specials = torch.tensor([0.0, -0.0, 1e-39, -3e-20, 4096.0, -1.5e5, 1e-30, 2.0 ** -40]).to(torch.bfloat16)
    for rb in range(n // 16):
        cnt = 40 + (rb * 7) % 25  # 40..64
        pos = set()
        while len(pos) < cnt:
            r = int(torch.randint(16, (1,), generator=g2))
            c = int(torch.randint(k, (1,), generator=g2))
            pos.add((rb * 16 + r, c))
            if len(pos) < cnt and c + 1 < k:
                pos.add((rb * 16 + r, c + 1))
        for i, (r, c) in enumerate(sorted(pos)):
            w[r, c] = specials[i % len(specials)].to("cuda")
    enc, why = mod._lzk_encode(w, max_rate=1.0)  # kernel stress: rate guard off (CAP per block still enforced)
    assert enc is not None, why
    assert mod._lzk_verify(w, enc) is None
    _, dec, probs = ec.my_decode(enc, n, k)
    assert torch.equal(dec, w.view(torch.int16).to(torch.int32) & 0xFFFF) and not probs
    print(f"[san] matrix {n}x{k} exceptions {enc['nexc']} max/blk {enc['maxblk']}", flush=True)
    fails = 0
    for (layer, m), c in mod.LZK_TABLE.items():
        cfg = c[1]
        lo = {1: 1, 8: 2, 16: 9, 32: 17}[m]
        for mm in sorted({1, lo, m}):
            if not mod._lzk_ok(mm, n, k, cfg):
                continue
            x = torch.randn((mm, k), generator=gen, device="cuda")
            cols = enc_cols = torch.nonzero(enc["rec"][:, 2 * 64 + 16]).flatten()
            # probe rows on exception columns
            ex = enc
            rows_exc = []
            rec = ex["rec"]
            for row in range(0, mm, 2):
                rb = row % (n // 16)
                col = int(rec[rb, row % int(rec[rb, 2 * 64 + 16])] & 0xFFFF)
                x[row].zero_()
                x[row, col] = 2.0 ** (3 + row % 5)
                rows_exc.append((row, col))
            xb = x.to(torch.bfloat16)
            o = mod._lzk_run(cfg, xb, enc, n)
            torch.cuda.synchronize()
            ref = xb.double() @ w.double().T
            err = float((o.double() - ref).norm() / ref.norm())
            pb, pz = 0, 0
            for row, col in rows_exc:
                e_ = (w[:, col].float() * float(x[row, col])).to(torch.bfloat16)
                d_ = o[row].view(torch.int16) != e_.view(torch.int16)
                z_ = (o[row] == 0) & (e_ == 0)
                pz += int((d_ & z_).sum())  # +0 vs -0 only (numerically equal)
                if bool((d_ & ~z_).any()):
                    pb += 1
                    j = int((d_ & ~z_).nonzero()[0])
                    print(f"   !! row {row} col {col} n {j}: got {float(o[row, j])!r} exp {float(e_[j])!r}", flush=True)
            ok = err < 5e-3 and pb == 0
            fails += 0 if ok else 1
            print(f"[san] {layer[:3]}{m} var{cfg[0]} S{cfg[1]} ev{cfg[2]} m={mm}: rel err {err:.1e} probe bad {pb} (signed-zero-only {pz}) "
                  f"{'OK' if ok else 'FAIL'}", flush=True)
    print(f"SAN_RUN {'ALL OK' if fails == 0 else f'{fails} FAIL'}", flush=True)


if __name__ == "__main__":
    main()
