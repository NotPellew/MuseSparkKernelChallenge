"""LAB A/A copy of stack/cand_stack8d.py (md5-checked): extension names aas8d_ only (attention, MoE, bf16_proj, gld), so
the copy builds and loads separately from stack8d in one process (A/A arm of stack8e's A/B). usage: python3 make_aa_s8d.py"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
s = (HERE / "cand_stack8d.py").read_text()
if hashlib.md5(s.encode()).hexdigest() != "1c73881733467fb67222300e3d266b92":
    sys.exit("cand_stack8d.py is not the expected base")
for a, b in (('name=f"np2b_muse_att_v298w1_{arch}"', 'name=f"aas8d_muse_att_v298w1_{arch}"'),
             ('name=f"np2rrw_dl_okc_moe_w4a16_v216x_ur_s8b_{tag}_sm{arch}"', 'name=f"aas8d_dl_okc_moe_w4a16_v216x_{tag}_sm{arch}"'),
             ('name=f"rw8e_dl_okc_bf16proj_v86y4_{arch}"', 'name=f"aas8d_dl_okc_bf16proj_v86y4_{arch}"'),
             ('name="gld_cublaslt_f32_v1"', 'name="aas8d_gld_cublaslt_f32_v1"')):
    if s.count(a) != 1:
        sys.exit(f"{s.count(a)}x {a}")
    s = s.replace(a, b)
s = "# LAB A/A copy of stack/cand_stack8d.py (1c738817): extension names aas8d_ only (stack/make_aa_s8d.py)\n" + s
(HERE / "v_aa_s8d.py").write_text(s)
print("v_aa_s8d.py", hashlib.md5(s.encode()).hexdigest())
