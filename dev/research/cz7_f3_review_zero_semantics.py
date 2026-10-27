import importlib.util
import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import reference
spec = importlib.util.spec_from_file_location("cand_cz7_f3_zero", os.path.join(ROOT, "dev/cz7/cand_cz7_f3.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._set_smem_caps()
assert mod._lsk_build() is not None, mod._LSK_ERR
q = 54
bits = torch.full((16, 64), 108 << 7, dtype=torch.int32, device="cuda")
w = bits.to(torch.int16).view(torch.bfloat16)
w[0, 0] = -0.0
lc, reason = mod._lskc_pack(w)
assert lc is not None, reason
state = {"review": w, "lc": {"review": lc}, "lp": {"review": mod._lsk_pack(w)}}
mod._lskc_exc(lc, 16, 1)
x = torch.zeros((1, 64), dtype=torch.bfloat16, device="cuda")
x[0, 0] = 8.0
compressed = mod._run(("lskc", (100, 1, 0, 0)), "review", x, 16, state)
plain = mod._run(("lsk", (0, 1, 0, 0)), "review", x, 16, state)
data = {"x": x, "config": {"m": 1, "n": 16, "k": 64, "layer": "review"}}
ref = reference.ref_kernel(data, {"review": w})
direct = (8.0 * w[:, 0].float()).to(torch.bfloat16)


def bit_values(t):
    return (t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF)


print("negative_zero_weight_bits", hex(int(bit_values(w[0, 0]))))
print("compressed_bits", hex(int(bit_values(compressed[0, 0]))))
print("plain_mma_bits", hex(int(bit_values(plain[0, 0]))))
print("fp64_reference_bits", hex(int(bit_values(ref[0, 0]))))
print("direct_product_bits", hex(int(bit_values(direct[0]))))
print("compressed_vs_direct_bit_mismatches", int((bit_values(compressed[0]) != bit_values(direct)).sum()))
print("compressed_vs_plain_bit_mismatches", int((bit_values(compressed) != bit_values(plain)).sum()))
print("compressed_vs_fp64_reference_bit_mismatches", int((bit_values(compressed) != bit_values(ref)).sum()))
print("plain_vs_fp64_reference_bit_mismatches", int((bit_values(plain) != bit_values(ref)).sum()))
torch.cuda.synchronize()
