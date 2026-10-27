import importlib.util
import os
import sys

import torch

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
sys.path.insert(0, ROOT)
import reference

spec = importlib.util.spec_from_file_location("r10c_sanitizer_review", os.path.join(ROOT, "dev/r10/cand_r10_c.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._set_smem_caps()
assert mod._lzk_build() is not None, mod._LZK_ERR
assert mod._lsk_build() is not None, mod._LSK_ERR
assert mod._rk_build() is not None, mod._RK_ERR

g = torch.Generator(device="cuda").manual_seed(1)
n, k = 128, 2048
w = (torch.randn((n, k), generator=g, device="cuda") / 45).to(torch.bfloat16)
enc0, why = mod._lzk_encode(w, max_rate=1.0)
assert enc0 is not None, why
q = enc0["q"]
specials = [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x0080, 0x8080,
            ((2 * q - 1) << 7) | 0x55, 0x8000 | ((2 * q - 1) << 7) | 0x7F,
            (2 * q + 16) << 7, 0x8000 | ((2 * q + 16) << 7) | 1,
            0x4580, 0xC580, 0x714D, 0xF14D]
positions = []
for rb in range(n // 16):
    cnt = [56, 0, 17, 40, 1, 58, 5, 33][rb]
    rr = torch.randint(16, (cnt,), generator=g, device="cuda") + rb * 16
    cc = torch.randperm(k, generator=g, device="cuda")[:cnt]
    positions.extend(zip(rr.tolist(), cc.tolist()))
wi = w.view(torch.int16)
for i, (r, c) in enumerate(positions):
    wi[r, c] = specials[i % len(specials)] if specials[i % len(specials)] < 32768 else specials[i % len(specials)] - 65536
enc, why = mod._lzk_encode(w, max_rate=1.0)
assert enc is not None, why
assert mod._lzk_verify(w, enc) is None
lc, why = mod._lskc_pack(w)
assert lc is not None, why
assert mod._lskc_exc(lc, 32, 4) is not None

bad = 0
launches = 0
for m in (1, 8, 16, 32):
    x = torch.randn((m, k), generator=g, device="cuda").to(torch.bfloat16)
    x[-1].zero_()
    x[-1, positions[0][1]] = 8.0
    ref = x.double() @ w.double().T
    for var in sorted(mod.LZK_VARS):
        for splits in (1, 2, 3, 4, 6, 8):
            for evict in (0, 1):
                cfg = (var, splits, evict, 0)
                if not mod._lzk_ok(m, n, k, cfg):
                    continue
                out = mod._lzk_run(cfg, x, enc, n)
                torch.cuda.synchronize()
                launches += 1
                err = float((out.double() - ref).norm() / ref.norm())
                exact_probe = torch.equal(out[-1], ref[-1].to(torch.bfloat16))
                if not err < 5e-3 or not exact_probe or not bool(torch.isfinite(out).all()):
                    bad += 1
                    print("BAD_LZK", m, cfg, err, exact_probe, flush=True)
    cfg = (138, 4, 0, 0)
    out = mod._lskc_run(cfg, x, lc, n)
    torch.cuda.synchronize()
    launches += 1
    err = float((out.double() - ref).norm() / ref.norm())
    exact_probe = torch.equal(out[-1], ref[-1].to(torch.bfloat16))
    if not err < 5e-3 or not exact_probe or not bool(torch.isfinite(out).all()):
        bad += 1
        print("BAD_LSKC", m, cfg, err, exact_probe, flush=True)
    print(f"SAN_MATRIX m={m} cumulative_launches={launches} bad={bad}", flush=True)

weights = {"router": reference.generate_weights(991)["router"]}
router = weights["router"]
hi = router.to(torch.bfloat16)
lo = (router - hi.float()).to(torch.bfloat16)
state = {"router_hi": hi.contiguous(), "router_lo": lo.contiguous()}
data = reference.generate_input(32, "router", seed=812)
try:
    out = mod._tmap(data["x"], 256, mod.RK_TABLE[("router", 32)][1], state)
    torch.cuda.synchronize()
except Exception as e:
    if "out of resource: shared memory" not in str(e):
        raise
    print(f"SAN_TMAP m=32 UNCOVERED sm_120 shared-memory limit: {e}", flush=True)
else:
    launches += 2
    ok, msg = reference.check_implementation(data, out, weights)
    print(f"SAN_TMAP m=32 ok={ok} {msg}", flush=True)
    bad += not ok
print(f"SAN_DRIVER {'ALL OK' if not bad else str(bad) + ' BAD'} launches={launches} exceptions={len(positions)} q={q}", flush=True)
sys.exit(1 if bad else 0)
