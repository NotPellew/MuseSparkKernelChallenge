import sys
import torch

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
PROB = ROOT + "/problems/moe_w4a16"
sys.path.insert(0, PROB)
import harness_local as H


def source_bit(o, half, bit):
    target = (6, 7, 8, 15)[bit] + 16 * half
    if o == 0:
        return target - 2
    if o == 1:
        return target - 6
    if o == 2:
        return (target - 12) % 32
    return (target - 8) % 32 if bit == 0 else target


def original_rows(rows, gated, device):
    out = torch.arange(rows, device=device)
    if not gated:
        return out
    rb, m = out // 16, out % 16
    return torch.where(m < 8, rb * 8 + m, rows // 2 + rb * 8 + m - 8)


def inverse(q, s, rows, gated):
    nrb = rows // 16
    qu = q.to(torch.int64) & 0xFFFFFFFF
    src = qu.view(nrb, 64, 8, 4, 4).permute(0, 2, 1, 4, 3)
    codes = torch.empty((rows, 4096), dtype=torch.uint8, device=q.device)
    cv = codes.view(nrb, 2, 8, 64, 4, 2, 4, 2)
    seen = []
    for mh in range(2):
        for hk in range(2):
            o = 2 * hk + mh
            for e in range(2):
                code = torch.zeros((nrb, 8, 64, 4, 4), dtype=torch.uint8, device=q.device)
                for b in range(4):
                    p = source_bit(o, e, b)
                    seen.append(p)
                    code |= ((src >> p) & 1).to(torch.uint8) << b
                cv[:, mh, :, :, :, hk, :, e] = code
    assert sorted(seen) == list(range(32))
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    sr = s.view(nrb, 64, 8, 4, 2).permute(0, 4, 2, 1, 3).reshape(rows, 256).contiguous()
    order = original_rows(rows, gated, q.device)
    original_packed = torch.empty_like(packed)
    original_scale = torch.empty_like(sr)
    original_packed[order] = packed
    original_scale[order] = sr
    return original_packed, original_scale


def check_one(mod, w, sf, gated):
    q, s = mod._mkw_repack_one(w, sf, gated)
    assert q.nbytes == w.nbytes, (q.nbytes, w.nbytes)
    assert s.nbytes == sf.nbytes, (s.nbytes, sf.nbytes)
    recovered_w, recovered_sf = inverse(q, s, w.shape[0], gated)
    expected_w = w.clone()
    expected_w[(sf.view(torch.uint8) == 0).repeat_interleave(8, dim=1)] = 0
    bad_w = int((recovered_w != expected_w).sum())
    bad_sf = int((recovered_sf != sf.view(torch.uint8)).sum())
    assert bad_w == 0 and bad_sf == 0, (bad_w, bad_sf)
    return w.numel(), sf.numel(), int((sf.view(torch.uint8) == 0).sum())


def main():
    mod = H.load_module(PROB + "/cand_r19_fc.py")
    weights = H.local_weights()
    total = [0, 0, 0]
    for name, gated in (("w13", True), ("w2", False)):
        for e in range(32):
            counts = check_one(mod, weights[name][e], weights[name + "_sf"][e], gated)
            total = [a + b for a, b in zip(total, counts)]
        print(f"{name}: 32/32 matrices inverted exactly; cumulative bytes codes={total[0]} scales={total[1]} zero_scales={total[2]}", flush=True)
    gen = torch.Generator(device="cuda").manual_seed(99173)
    for gated in (False, True):
        w = torch.randint(0, 256, (16, 2048), generator=gen, device="cuda", dtype=torch.uint8)
        sf = torch.randint(0, 256, (16, 256), generator=gen, device="cuda", dtype=torch.uint8)
        sf[::3, ::5] = 0
        check_one(mod, w, sf, gated)
    print("synthetic zero-scale canonicalization: 2/2 exact value-lossless inverses", flush=True)
    print(f"ALL OK: {total[0]} code bytes and {total[1]} scale bytes recovered; packed sizes unchanged", flush=True)


if __name__ == "__main__":
    main()
