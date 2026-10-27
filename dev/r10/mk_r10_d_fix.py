"""Build cand_r10_d.py = cand_r10_c.py with exactly two changes, produced through the r10 generator (mk_r10.py):

  1. LSKC_TABLE = the board's full lskc table (dev/cz7/cand_cz7_f3.py, parsed from that file, not retyped) instead of only qkv16.
     The lskc stage runs before the lzk stage (mk_r10.py order), so every shape whose lzk entry is not adopted (lzk build failure,
     failed per-entry check, layer not compressed) keeps the board's lskc entry. Where lzk is adopted it overwrites the lskc entry
     exactly as before; qkv16 (lskc C138 S4) and unp32 (cublas_t, no board lskc entry) are unchanged.
  2. The stale comment `fp32 value bits [64]` on the RECW line inside the lzk CUDA source (a C++ comment: the compiled code is
     identical) now says BF16 bit pattern.

mk_r10.py itself, lskc_r10.py, lzk_core_final.py, lzk_int_final.py and _extra_b.py (cuBLASLt tail) are not modified.
usage: python3 dev/r10/mk_r10_d_fix.py [out=dev/r10/cand_r10_d.py]
"""
import ast
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "cand_r10_d.py")

# the board's lskc table, taken from the board file itself
board = ast.parse(open(os.path.join(ROOT, "dev/cz7/cand_cz7_f3.py")).read())
tabs = []
for n in board.body:  # source order; the frozen table is the last assignment
    if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "LSKC_TABLE" for t in n.targets):
        tabs.append(n.value)
    elif isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "LSKC_TABLE" and n.value is not None:
        tabs.append(n.value)
board_tab = ast.literal_eval(tabs[-1])  # the frozen (last) assignment
assert len(board_tab) == 8, board_tab

# r10_c's lzk table, taken from r10_c itself
c = ast.parse(open(os.path.join(HERE, "cand_r10_c.py")).read())
lzk_tab = ast.literal_eval([n.value for n in c.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "LZK_TABLE" for t in n.targets)][-1])
assert len(lzk_tab) == 8

tmp = out + ".gen"
note = ("r10_d = r10_c lzk entries (qkv1/qkv8 on Z17 S3) + the board's FULL lskc table (cz7_f3): lskc is applied before lzk, lzk overrides "
        "where it is adopted, every other shape keeps the board's lskc entry (lzk build failure / failed check = board path); qkv16 lskc C138 S4 as in r10_c")
subprocess.run([sys.executable, os.path.join(HERE, "mk_r10.py"), tmp, "--note", note, "--lzk", repr(lzk_tab), "--lskc", repr(board_tab),
                "--extra", os.path.join(HERE, "_extra_b.py")], check=True, cwd=HERE)
src = open(tmp).read()
os.remove(tmp)

old = "fp32 value bits [64], CSR row starts [17] + pad"
new = "BF16 bit pattern in the low 16 bits [64], CSR row starts [17] + pad"
assert src.count(old) == 1, src.count(old)
src = src.replace(old, new)
open(out, "w").write(src)
print(out, hashlib.md5(src.encode()).hexdigest(), len(src.splitlines()), "lines")
