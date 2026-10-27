import importlib.util
import json
import os
import sys

import torch

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
WORK = os.path.join(ROOT, "dev/research/r10d_review_work")
sys.path.insert(0, ROOT)
spec = importlib.util.spec_from_file_location("r10d_lskc_sanitizer", os.path.join(ROOT, "dev/r10/cand_r10_d.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._set_smem_caps()
assert mod._lsk_build() is not None, mod._LSK_ERR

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
lc, why = mod._lskc_pack(w)
assert lc is not None, why

entries = sorted(mod.LSKC_TABLE.items())
configs = sorted({choice[1] for key, choice in entries})
assert len(entries) == 8 and len(configs) == 7
for cfg in configs:
    bn = mod.LSKC_VARS[cfg[0]][1] * 16
    assert mod._lskc_exc(lc, bn, cfg[1]) is not None, cfg

bad = 0
launches = 0
rows = []
skipped = []
for m in (1, 8, 16, 32):
    x = torch.randn((m, k), generator=g, device="cuda").to(torch.bfloat16)
    x[-1].zero_()
    x[-1, positions[0][1]] = 8.0
    ref = x.double() @ w.double().T
    for cfg in configs:
        if not mod._lskc_ok(m, n, k, cfg):
            skipped.append({"m": m, "config": list(cfg), "reason": "outside kernel row/geometry limits"})
            continue
        out = mod._lskc_run(cfg, x, lc, n)
        torch.cuda.synchronize()
        launches += 1
        err = float((out.double() - ref).norm() / ref.norm())
        exact_probe = torch.equal(out[-1], ref[-1].to(torch.bfloat16))
        finite = bool(torch.isfinite(out).all())
        shape_dtype = out.dtype == torch.bfloat16 and tuple(out.shape) == (m, n)
        ok = err < 5e-3 and exact_probe and finite and shape_dtype
        keys = [str(key) for key, choice in entries if choice[1] == cfg]
        row = {"m": m, "config": list(cfg), "formatted": mod._fmt(("lskc", cfg)), "entries": keys,
               "error": err, "exact_probe": exact_probe, "finite": finite, "shape_dtype": shape_dtype, "ok": ok}
        rows.append(row)
        print("SAN_LSKC " + json.dumps(row), flush=True)
        if not ok:
            bad += 1

coverage = []
for key, choice in entries:
    layer, m = key
    cfg = choice[1]
    hit = any(row["m"] == m and tuple(row["config"]) == cfg and row["ok"] for row in rows)
    coverage.append({"entry": str(key), "covered_at_bucket_m": hit})
    if not hit:
        bad += 1
assert all(row["covered_at_bucket_m"] for row in coverage), coverage

tool = os.environ.get("SAN_TOOL", "unspecified")
results = {"tool": tool, "device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
           "matrix": [n, k], "exceptions": len(positions), "q": q, "configs": len(configs),
           "launches": launches, "bad": bad, "coverage": coverage, "skipped_unsupported": skipped, "rows": rows}
with open(os.path.join(WORK, f"lskc_sanitizer_{tool}.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"SAN_LSKC_DRIVER {'ALL OK' if not bad else str(bad) + ' BAD'} tool={tool} launches={launches} configs={configs}", flush=True)
sys.exit(1 if bad else 0)
