"""Build cand_r12_lab2.py = cand_r11_b.py + the L2 prepare-only lab. Does not modify the base file.

usage: python3 dev/r12/mk_lab2.py
"""
import ast
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BASE = os.path.join(ROOT, "dev", "r11", "cand_r11_b.py")
LT = os.path.join(ROOT, "dev", "r10", "lt_r10.py")
TAIL = os.path.join(HERE, "lab2_tail.py")
OUT = os.path.join(HERE, "cand_r12_lab2.py")
BASE_MD5 = "2543c8d7b04ef121db8fa597a56650bc"

base = open(BASE).read()
assert hashlib.md5(base.encode()).hexdigest() == BASE_MD5, "cand_r11_b.py changed; lab must be built on 2543c8d7"
assert base.startswith("# okc: problem=muse_bf16_proj"), "missing problem tag"
lt = open(LT).read()
mark = '_LT_SRC = r"""'
i = lt.index(mark) + len(mark)
j = lt.index('"""', i)
src = lt[i:j]
assert '"""' not in src, "LT source contains a triple quote; the raw-string wrap would break"
assert not src.rstrip().endswith("\\"), "LT source ends with a backslash"
assert "void lt_gemm" in src and "torch::Tensor lt_algos" in src
tail = open(TAIL).read()
for bad in ("import reference", "import subprocess", "import socket", "urllib", "okc submit"):
    assert bad not in tail, bad
assert "_LT_LAB_SRC" in tail and "def _r12_lab" in tail
body = base if base.endswith("\n") else base + "\n"
body += "\n_LT_LAB_SRC = r\"\"\"" + src
if not src.endswith("\n"):
    body += "\n"
body += "\"\"\"\n" + (tail if tail.startswith("\n") else "\n" + tail)
ast.parse(body)
open(OUT, "w").write(body)
print(OUT, hashlib.md5(body.encode()).hexdigest()[:8], len(body.splitlines()), "lines")
