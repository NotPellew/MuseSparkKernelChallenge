"""Generate cand_vj_np2qk.py = cand_vj_np2c.py (read only, md5-checked) + OP3: the qkv projection's sk2 config per tokr
picked from the lab sweep (lab/make_qk.py, job 0395). Only the picked configs are added to bfp_SK2_CONFIGS; every
other layer and T is np2c's. vjeux's sk2 template is unchanged (CL = cluster K-split, DSMEM reduction to rank 0).
usage: python3 problems/decode_layer/rebase/make_np2qk.py 8=<config> 16=<config> 32=<config>
       (a tokr left out keeps np2c's pick)"""
import hashlib
import importlib.util
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
NP2C_MD5 = "ef265935566ed8d2a51754311754e448"
OUT = HERE / "cand_vj_np2qk.py"
s = (HERE / "cand_vj_np2c.py").read_text()
if hashlib.md5(s.encode()).hexdigest() != NP2C_MD5:
    sys.exit("cand_vj_np2c.py is not the np2c this generator was written for")
spec = importlib.util.spec_from_file_location("mkqk", HERE / "lab" / "make_qk.py")
sweep_src = (HERE / "lab" / "make_qk.py").read_text()
SWEEP = {}
exec(sweep_src[sweep_src.index("SWEEP = ["):sweep_src.index("]\n", sweep_src.index("SWEEP = [")) + 2], {}, SWEEP)
SWEEP = {c[0]: c for c in SWEEP["SWEEP"]}
picks = dict(a.split("=") for a in sys.argv[1:])
for t, n in picks.items():
    if t not in ("8", "16", "32") or n not in SWEEP:
        sys.exit(f"bad pick {t}={n}; sweep configs: {sorted(SWEEP)}")


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:110]!r}")
    s = s.replace(old, new)


used = sorted(set(picks.values()))
sub("""    ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
]""", """    ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
    # NotPellew np2qk (OP3): qkv configs picked from the lab sweep (lab/make_qk.py, job 0395)
""" + "".join(f"    {SWEEP[n]!r},\n" for n in used) + "]")
for t, n in sorted(picks.items()):
    old = [ln for ln in s.splitlines() if ln.startswith(f"    ('qkv_gate', {t}): ")]
    if len(old) != 1:
        sys.exit(f"PICK line for qkv_gate {t} not found")
    sub(old[0] + "\n", f"    ('qkv_gate', {t}): '{n}',   # NotPellew np2qk (OP3), was {old[0].split(': ')[1].rstrip(',')}\n")
sub('''            name=f"np2c_dl_okc_bf16proj_v86y4_{arch}"''', '''            name=f"np2q_dl_okc_bf16proj_v86y4_{arch}"''')
sub("# Changes by team NotPellew (", "# Changes by team NotPellew (cand_vj_np2qk = cand_vj_np2c + OP3 qkv sk2 configs "
    + " ".join(f"{t}={n}" for t, n in sorted(picks.items())) + ", rebase/make_np2qk.py;\n# ", 1)
OUT.write_text(s)
print(f"wrote {OUT} {len(s.encode())} bytes md5 {hashlib.md5(s.encode()).hexdigest()} picks {picks}")
