"""LAB o8-cz (information only, never submit): <frozen base> + dev/cz7/cand_cz7_f3.py's lskc kernel/packing (pinned
copy o8/cz7_f3_snapshot.py; names prefixed _cz_ / CZ_, CUDA variant list trimmed to the frozen F3 table's lskc
variants, built as its own load_inline module) + o8/lab_cz_tail.py (prepare-time in-layer A/B, then restore).
usage: python make_lab_cz.py <base.py> <out.py>"""
import hashlib
import io
import os
import re
import sys
import tokenize

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "cz7_f3_snapshot.py")
BASE, OUT = sys.argv[1:3]
cz = open(SRC).read()
sha = hashlib.sha256(cz.encode()).hexdigest()


def last_block(start_pat, end_pat):
    i = cz.rindex(start_pat)
    j = cz.index(end_pat, i + len(start_pat)) + len(end_pat)
    return cz[i:j]


cuda = last_block('_LSK_SRC = r"""', '\n"""\n')
cpp = last_block('_LSK_CPP = """', '\n"""\n')
assert "lskc_launch" in cuda and "LSKC_VARIANTS2" in cuda
i = cz.rindex("LSKC_VARS = {")
j = cz.index("\n\n\n", i)
consts = cz[i:j] + "\n"
funcs = ""
for name in ("_lskc_decode_mirror", "_lskc_pack", "_lskc_exc"):
    i = cz.rindex(f"\ndef {name}(") + 1
    j = cz.index("\n\n\n", i)
    funcs += cz[i:j] + "\n\n\n"
i = cz.rindex("LSKC_TABLE = {")
j = cz.index("\n}\n", i) + 3
table = cz[i:j]
need = sorted({int(m) for m in re.findall(r"\('lskc', \((\d+),", table)})
assert need, table
# CUDA: keep only the table's compressed variants (one load_inline build of ~5 kernels instead of 40)
d0 = cuda.index("#define LSK_VARIANTS(X)")
d1 = cuda.index("int64_t lskc_launch(")
rows = {}
for m in re.finditer(r"X\((\d+), (\d+), (\d+), (\d+), (false|true), (\d+), (false|true)\)", cuda[d0:d1]):
    rows[int(m.group(1))] = m.group(0)
assert all(v in rows for v in need), (need, sorted(rows))
macro = "// lab: only the frozen F3 table's compressed variants\n#define LSK_VARIANTS(X) \\\n  " + " ".join(
    rows[v] for v in need) + "\n\n"
cuda = cuda[:d0] + macro + cuda[d1:]
cuda = cuda.replace("_LSK_SRC = r", "_CZ_SRC = r", 1)
cpp = cpp.replace("_LSK_CPP = ", "_CZ_CPP = ", 1)
# python part: rename
py = consts + "\n\n" + funcs + table + "\n"
ren = {"LSKC_VARS": "CZ_LSKC_VARS", "LSKC_EXC_MAX": "CZ_LSKC_EXC_MAX", "LSKC_CAP_MAX": "CZ_LSKC_CAP_MAX",
       "LSKC_LAYERS": "CZ_LSKC_LAYERS", "_lskc_decode_mirror": "_cz_decode_mirror", "_lskc_pack": "_cz_pack",
       "_lskc_exc": "_cz_exc", "LSKC_TABLE": "CZ_TABLE"}
toks = []
for tok in tokenize.generate_tokens(io.StringIO(py).readline):
    if tok.type == tokenize.NAME and tok.string in ren:
        tok = tok._replace(string=ren[tok.string])
    toks.append(tok)
py = tokenize.untokenize(toks)
names_left = {t.string for t in tokenize.generate_tokens(io.StringIO(py).readline) if t.type == tokenize.NAME}
for bad in names_left:
    assert not (bad.startswith("LSKC_") or bad.startswith("_lskc_") or bad in ("_LSK", "_run", "M_BUCKETS")), bad
# keep only the table's variants in CZ_LSKC_VARS (the build has only those)
py = py.replace("CZ_LSKC_VARS = {", "CZ_LSKC_VARS_ALL = {", 1) + (
    "CZ_LSKC_VARS = {v: CZ_LSKC_VARS_ALL[v] for v in %r}\n" % (need,))
header = ("\n\n# ============================================================================ LAB o8-cz: lskc (dev/cz7/cand_cz7_f3.py)\n"
          "# Pinned copy o8/cz7_f3_snapshot.py (sha256 %s): the lskc CUDA source (variant list trimmed to the frozen F3 table's\n"
          "# compressed variants %s), its packing / exception lists (exceptions = col << 16 | the weight's own BF16 bits) and\n"
          "# the F3 table. Lab only: built and used by the prepare-time measurement below, never by kernel_fn.\n"
          % (sha[:16], need))
base = open(BASE).read()
tail = open(os.path.join(HERE, "lab_cz_tail.py")).read()
out = base.rstrip("\n") + "\n" + header + cuda + "\n" + cpp + "\n" + py + tail
open(OUT, "w").write(out)
print("wrote", OUT, "variants", need, "lines", len(out.splitlines()))
