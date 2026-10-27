"""R4c = cand_r4b_frozen.py + the BF16 port of the dead mega/SSQ post-norm-weight path (pre-submit review m1).

The MoE r8 snapshot brought back `const float* nw` ("(1 + post_norm_w) fp32") in GemmArgs, the SSQ epilogue's FP32
read of it and host mega()'s `nw.data_ptr<float>()`. None of it runs (the mega variant list is emptied in _ms_setup,
SSQ is never instantiated), but the board file cand_f1b_bf16nw.py had already ported exactly these three sites to BF16
(PRESUBMIT_opus_cand_f1b.md B1 fix item 3). Same port here; every instantiated kernel is unchanged.
usage: python patch_r4c.py <in.py> <out.py>
"""
import sys

src = open(sys.argv[1]).read()
subs = [
    ("  const float* nw;           // SSQ epilogue: (1 + post_norm_w) fp32 [HD]\n",
     "  const __nv_bfloat16* nw;   // SSQ epilogue: post_norm_w as given (bf16 [HD]); 1 + w formed in FP32\n"),
    ("          const float z0 = acc[b][n][h] * gs * __ldg(a.nw + row);\n"
     "          const float z1 = acc[b][n][2 + h] * gs * __ldg(a.nw + row + 8);\n",
     "          const float z0 = acc[b][n][h] * gs * (1.f + __bfloat162float(a.nw[row]));\n"
     "          const float z1 = acc[b][n][2 + h] * gs * (1.f + __bfloat162float(a.nw[row + 8]));\n"),
    ("  a.nw = nw.data_ptr<float>();\n",
     "  TORCH_CHECK(nw.scalar_type() == at::kBFloat16, \"mega: post_expert_norm must be bf16\");\n"
     "  a.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());\n"),
    ("of 8 CTAs per token (DSMEM row sums, PDL; plan key cbnd); TUNE3B A/Bs them in-layer against the file's plans.\n",
     "of 8 CTAs per token (DSMEM row sums, PDL; plan key cbnd); TUNE3B A/Bs them in-layer against the file's plans.\n\n"
     "Round 4c (r4/patch_r4c.py): cand_r4b_frozen.py with the unused mega/SSQ post-norm-weight path ported back to BF16\n"
     "(as in cand_f1b_bf16nw.py); no instantiated kernel changes.\n"),
]
for old, new in subs:
    n = src.count(old)
    assert n == 1, (n, old[:80])
    src = src.replace(old, new)
assert "data_ptr<float>();\n  a.ssq" not in src
open(sys.argv[2], "w").write(src)
print("ok", sys.argv[2])
