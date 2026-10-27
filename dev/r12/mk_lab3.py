"""Build cand_r12_lab3.py = cand_r12_a.py + the router rk SA=1 probe. Does not modify either input.

usage: python3 dev/r12/mk_lab3.py
"""
import ast
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "cand_r12_a.py")
TAIL = os.path.join(HERE, "lab3_tail.py")
OUT = os.path.join(HERE, "cand_r12_lab3.py")
BASE_MD5 = "fb695806"

base = open(BASE).read()
got = hashlib.md5(base.encode()).hexdigest()[:8]
assert got == BASE_MD5, f"cand_r12_a.py md5 {got} != {BASE_MD5}"
assert base.startswith("# okc: problem=muse_bf16_proj")
tail = open(TAIL).read()
for bad in ("import reference", "import subprocess", "import socket", "urllib", "okc submit"):
    assert bad not in tail, bad
assert "def _r12_rk_lab" in tail and "SA, 1, 0, 0, 0" not in tail
# SA is passed as a positional 1 in rk_launch. Guard the literal call instead.
assert "sc, 1, 0, 0, 0, stream" in tail
body = base if base.endswith("\n") else base + "\n"
body += "\n" + tail
ast.parse(body)
open(OUT, "w").write(body)
print(OUT, hashlib.md5(body.encode()).hexdigest()[:8], len(body.splitlines()), "lines")
