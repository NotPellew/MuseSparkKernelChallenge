import importlib.util
import os
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("cand_cz7_f3_race", os.path.join(ROOT, "dev/cz7/cand_cz7_f3.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._set_smem_caps()
assert mod._lsk_build() is not None, mod._LSK_ERR

n, k, q = 256, 1024, 54
gen = torch.Generator(device="cuda").manual_seed(9981)
exponent = torch.randint(2 * q, 2 * q + 16, (n, k), device="cuda", generator=gen)
bits = (torch.randint(0, 2, (n, k), device="cuda", generator=gen) << 15) | (exponent << 7)
bits |= torch.randint(0, 128, (n, k), device="cuda", generator=gen)
w = bits.to(torch.int16).view(torch.bfloat16)
patterns = torch.tensor([0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F,
                         (2 * q - 1) << 7, 0x8000 | ((2 * q - 1) << 7)], dtype=torch.int32, device="cuda")
block = w.view(torch.int16)[:4, :64]
block.copy_((patterns[torch.arange(256, device="cuda") % len(patterns)] & 0xFFFF).to(torch.int16).view(4, 64))
lc, reason = mod._lskc_pack(w)
assert lc is not None, reason
assert lc["nexc"] == 256
state = {"review": w, "lc": {"review": lc}}
configs = [
    (132, 2, (1,)),
    (102, 2, (2, 8)),
    (138, 2, (9, 16)),
    (108, 2, (17, 32)),
    (132, 3, (1, 2, 8)),
    (138, 4, (9, 16)),
    (104, 1, (9, 16)),
]
runs = 0
for var, split, ms in configs:
    bn = mod.LSKC_VARS[var][1] * 16
    record = mod._lskc_exc(lc, bn, split)
    assert record is not None and record[2] == 256
    for m in ms:
        x = torch.randn((m, k), device="cuda", generator=gen).bfloat16()
        x[0].zero_()
        x[0, 0] = 8.0
        output = mod._run(("lskc", (var, split, runs % 2, 0)), "review", x, n, state)
        torch.cuda.synchronize()
        assert output.shape == (m, n) and output.dtype == torch.bfloat16
        runs += 1
        print("RACE_CASE_OK", var, split, m, flush=True)
print("RACE_DRIVER_OK", runs, flush=True)
