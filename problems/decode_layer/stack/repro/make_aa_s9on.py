"""LAB ONLY: A/A copy of repro/s9_o1on.py (stack9, O1 forced ON) for the K=30 skew rate test's side s9onB (prereg v2, KernelLab 2026-10-31).
Extension names aas9onb_ only for the four builds the stack's own prepare makes (attention, MoE (all four configs share the prefix),
bf16_proj, gld cuBLASLt): the copy builds and loads separately from s9on in one process, exactly like make_aa_s8d.py (aas8d_) did for the
stack8e A/B. NOT renamed (same as every A/A so far): the v18 sub-modules (muse_cublaslt_v1, olayer, v10_tune, qbig_*), which no skew case reaches
(they claim m = 65..256 only; the skew cases are T <= 16) and which all other stacks load under the same names anyway.
usage: python3 make_aa_s9on.py  ->  v_aa_s9on.py (prints its md5)"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
BASE_MD5 = "950fa6bfe38bb80ef425f58e2f2552f1"   # repro/s9_o1on.py (stack9/MD5SUMS)
s = (HERE / "s9_o1on.py").read_text()
if hashlib.md5(s.encode()).hexdigest() != BASE_MD5:
    sys.exit("s9_o1on.py is not the expected base")
for a, b in (('name=f"np2b_muse_att_v298w1_{arch}"', 'name=f"aas9onb_muse_att_v298w1_{arch}"'),
             ('name=f"np2rrw_dl_okc_moe_w4a16_v216x_ur_s8b_{tag}_sm{arch}"', 'name=f"aas9onb_dl_okc_moe_w4a16_v216x_ur_s8b_{tag}_sm{arch}"'),
             ('name=f"s9b_dl_okc_bf16proj_v86y4_{arch}"', 'name=f"aas9onb_dl_okc_bf16proj_v86y4_{arch}"'),
             ('name="gld_cublaslt_f32_v1"', 'name="aas9onb_gld_cublaslt_f32_v1"')):
    if s.count(a) != 1:
        sys.exit(f"{s.count(a)}x {a}")
    s = s.replace(a, b)
s = f"# LAB ONLY: A/A copy of repro/s9_o1on.py ({BASE_MD5[:8]}): extension names aas9onb_ only (stack/repro/make_aa_s9on.py); never submit\n" + s
out = HERE / "v_aa_s9on.py"
out.write_text(s)
print(out.name, hashlib.md5(s.encode()).hexdigest())
