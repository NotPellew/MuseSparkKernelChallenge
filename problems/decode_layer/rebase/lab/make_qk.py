"""LAB: OP3, the qkv projection's sk2 grid at T <= 32 (96 CTAs of 24 rows on 132 SMs, 4 consumer warps each; ROOFLINE
§14 OP3). One variant with extra qkv sk2 configs compiled in, picked per run by env:
  NP_QK=<config name> (every tokr) or NP_QK8 / NP_QK16 / NP_QK32 (one tokr); unset = np2c's picks.
Configs (vjeux's sk2 template as is; CL = cluster K-split with a DSMEM reduction to rank 0; UPW 1 = 256-k stages, so
rings for 2-3 CTAs per SM keep 3-7 stages):
  qkS_c2_r100     R 24, 4 k-warps, 512-k stages, CL 2 -> 192 CTAs (2 per SM on 60 SMs)
  qkS_u1c2_r100   R 24, 4 k-warps, 256-k stages, CL 2 -> 192 CTAs (tokr 8 / 16)
  qkS_u1c2_r72    the same with a 72 KB ring (tokr 32 at 2 per SM)
  qkS_u1c3_r44    R 24, 4 k-warps, 256-k stages, CL 3 -> 288 CTAs, 3 per SM (tokr 8)
  qkS_w8_r176     R 24, 8 k-warps, 512-k stages, CL 1 ->  96 CTAs with twice the consumer warps (issue-bound test)
  qkS_w8c2_r100   R 24, 8 k-warps, 512-k stages, CL 2 -> 192 CTAs
The bf16_proj extension is renamed np2qk_ (attention / MoE builds are np2c's).
usage: python3 problems/decode_layer/rebase/lab/make_qk.py"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
NP2C_MD5 = "ef265935566ed8d2a51754311754e448"
s = (HERE.parent / "cand_vj_np2c.py").read_text()
if hashlib.md5(s.encode()).hexdigest() != NP2C_MD5:
    sys.exit("cand_vj_np2c.py is not the np2c this generator was written for")


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:110]!r}")
    s = s.replace(old, new)


SWEEP = [
    ("qkS_c2_r100", "qkv_gate", 2304, 24, 3, 1, 4, 2, 1, 2),
    ("qkS_u1c2_r100", "qkv_gate", 2304, 24, 3, 1, 4, 1, 1, 2),
    ("qkS_u1c2_r72", "qkv_gate", 2304, 24, 3, 1, 4, 1, 1, 2),
    ("qkS_u1c3_r44", "qkv_gate", 2304, 24, 3, 1, 4, 1, 1, 3),
    ("qkS_w8_r176", "qkv_gate", 2304, 24, 3, 1, 8, 1, 1, 1),
    ("qkS_w8c2_r100", "qkv_gate", 2304, 24, 3, 1, 8, 1, 1, 2),
]
sub("""    ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
]""", """    ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
    # NotPellew lab (OP3 sweep, make_qk.py): extra qkv configs, picked by NP_QK / NP_QK<tokr>
""" + "".join(f"    {c!r},\n" for c in SWEEP) + "]")
sub("""            if bfp_SK2_PICK.get((layer, tokr)) != name:
                continue""", """            if bfp_SK2_PICK.get((layer, tokr)) != name and not name.startswith("qkS_"):   # NotPellew lab: sweep configs
                continue""")
sub('''def bfp__sk2_name(layer, m):
    return bfp_SK2_PICK[(layer, bfp__sk2_tokr(m))]''', '''def bfp__sk2_name(layer, m):
    if layer == "qkv_gate":   # NotPellew lab (OP3 sweep): NP_QK<tokr> / NP_QK override the qkv config
        import os as _qk_os
        tk_ = bfp__sk2_tokr(m)
        o_ = _qk_os.environ.get(f"NP_QK{tk_}") or _qk_os.environ.get("NP_QK")
        if o_:
            return o_
    return bfp_SK2_PICK[(layer, bfp__sk2_tokr(m))]''')
sub('''            name=f"np2c_dl_okc_bf16proj_v86y4_{arch}"''', '''            name=f"np2qk_dl_okc_bf16proj_v86y4_{arch}"''')
(HERE / "v_qk.py").write_text(s)
print(f"wrote v_qk.py md5 {hashlib.md5(s.encode()).hexdigest()}; sweep configs: {[c[0] for c in SWEEP]}")
