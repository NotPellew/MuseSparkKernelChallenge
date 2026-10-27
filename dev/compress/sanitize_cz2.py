"""LOCAL: run every czk instantiation / code path once (no timing) for compute-sanitizer. Measurement only.
  dev/gpurun compute-sanitizer --tool memcheck .venv-judge/bin/python dev/compress/sanitize_cz2.py [--quick]
"""
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "h200_lab"))
spec = importlib.util.spec_from_file_location("lab_cz2", os.path.join(HERE, "lab_cz2.py"))
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)
quick = "--quick" in sys.argv
dev = "cuda"
L._build()
ctx = L.Ctx(dev)
# small matrices with the real distribution but ~1% exceptions (to exercise the overflow patch loop)
bad = 0
for (n, k) in ((256, 2048), (1024, 4096)) if not quick else ((256, 2048),):
    g = torch.Generator(device=dev).manual_seed(n + k)
    w = (torch.randn((n, k), generator=g, device=dev) / k ** 0.5)
    w[torch.rand((n, k), generator=g, device=dev) < 0.01] *= 1e-4  # tiny -> exceptions
    w = w.to(torch.bfloat16)
    enc = L.encode(w)
    wp = L.encode_plain(w)
    assert torch.equal(L.decode_matrix(enc).view(torch.int16), w.view(torch.int16))
    for m in (1, 3, 8, 9, 16, 17, 32):
        x = L.make_x(m, k, dev, seed=m)
        ref = x.double() @ w.double().T
        for c in [(1, 8, 1, 4), (1, 8, 2, 8), (2, 4, 3, 4), (4, 2, 4, 4), (8, 1, 1, 4), (1, 4, 4, 8), (4, 1, 2, 4),
                  (2, 2, 8, 4)]:
            if not L.cfg_ok(n, k, m, c):
                continue
            seg = L.segments(enc, n, c[0], c[2])
            for mode in (0, 1, 2, 3, 4):
                o = L.run_cz(x, wp if mode in (0, 4) else enc["s"], wp if mode in (0, 4) else enc["c"], n, c, mode, seg,
                             None if mode in (0, 4) else enc, ctx)
                torch.cuda.synchronize()
                if mode != 2:
                    e = L.rel_err(o, ref)
                    if not e < 5e-3:
                        bad += 1
                        print("BAD", n, k, m, c, mode, e)
            for d in (8, 16):
                cc = (c[0], c[1], c[2], d)
                if c[0] * c[1] * d * 1024 > L.CA_SMEM["max"]:
                    continue
                for mode in ((5, 6) if d == 8 else (5,)):
                    plain = mode == 6
                    o = L.run_cz(x, wp if plain else enc["s"], wp if plain else enc["c"], n, cc, mode, seg,
                                 None if plain else enc, ctx)
                    torch.cuda.synchronize()
                    e = L.rel_err(o, ref)
                    if not e < 5e-3:
                        bad += 1
                        print("BAD", n, k, m, cc, mode, e)
            cc = (c[0], c[1], c[2], 8)
            if (n // 16) % (2 * c[0]) == 0 and c[0] * c[1] * 8 * 2048 <= L.CA_SMEM["max"]:
                seg2 = L.segments(enc, n, 2 * c[0], c[2])
                for mode in (7, 8):
                    plain = mode == 8
                    o = L.run_cz(x, wp if plain else enc["s"], wp if plain else enc["c"], n, cc, mode, seg2,
                                 None if plain else enc, ctx)
                    torch.cuda.synchronize()
                    e = L.rel_err(o, ref)
                    if not e < 5e-3:
                        bad += 1
                        print("BAD", n, k, m, cc, mode, e)
            print(f"ok n{n} k{k} m{m} {c} segmax={seg['max']}", flush=True)
        if quick:
            break
# decode-throughput kernels
sp = torch.randint(0, 255, (4096 * 16,), dtype=torch.uint8, device=dev)
cp = torch.randint(0, 255, (4096 * 8,), dtype=torch.uint8, device=dev)
sink = torch.zeros(1024, dtype=torch.int32, device=dev)
for nm in ("czd_raw", "czd_triv", "czd_dec"):
    L._launch(nm, (8, 1), 256, 0, [("p", sp), ("p", cp), ("p", sink), ("l", 4096), ("u", 53 * 0x01010101)])
torch.cuda.synchronize()
print("DONE bad =", bad)
