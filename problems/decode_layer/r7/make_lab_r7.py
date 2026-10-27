"""Round 7 LAB (information only): the board file cand_r4c_frozen.py + the MoE track's r14_fm kernels under an _mt_
prefix (not used by kernel_fn) + chain_tax.py's kernels + lab_r7_tail.py (prepare-time measurements, then restore).
usage: python make_lab_r7.py <out.py>"""
import hashlib
import io
import os
import re
import sys
import tokenize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
BASE = os.path.join(ROOT, "problems/decode_layer/cand_r4c_frozen.py")
MOE = os.path.join(ROOT, "problems/moe_w4a16/cand_r14_fm.py")
CT = os.path.join(ROOT, "h200/candidates/decode_layer/lab/chain_tax.py")
OUT = sys.argv[1]
PARTS = sys.argv[2] if len(sys.argv) > 2 else ""  # e.g. "moe": only that lab part

ms = open(MOE).read()
a = ms.index('CUDA_SRC = r"""')
b = ms.index("# ----------------------------------------------------------------------------------------------- python driver")
c = ms.index("\nHD = 4096\n", b) + 1
d = ms.index("\n# --------------------------------------------------------------------------------------------- fallbacks", c)
code = ms[a:b] + "\n\n" + ms[c:d]
names = set()
for m in re.finditer(r"^(?:def |class )?([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|\(|:)", code, re.M):
    names.add(m.group(1))
for m in re.finditer(r"^([A-Za-z_][A-Za-z0-9_]*), ([A-Za-z_][A-Za-z0-9_]*) =", code, re.M):
    names.add(m.group(1))
    names.add(m.group(2))
for m in re.finditer(r"^for (_[A-Za-z0-9_]+), (_[A-Za-z0-9_]+) in", code, re.M):
    names.add(m.group(1))
    names.add(m.group(2))
for m in re.finditer(r"^    for (_[A-Za-z0-9_, ]+) in", code, re.M):
    for n in m.group(1).split(","):
        names.add(n.strip())
names |= {"_gated", "_nw", "_ks", "_rb", "_nt8", "_dss", "_minb", "_ad", "_h", "_b", "_shapes"}
names -= {"t", "i", "o", "c", "s", "q", "w", "e", "h", "m", "b", "a", "lines", "out", "word", "half", "code", "rb",
          "k", "x", "y", "g", "n", "v", "r", "d", "p", "global"}
names = {n for n in names if n not in ("torch", "triton", "tl", "math", "os", "time", "hashlib", "statistics")}
toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
res = []
for tok in toks:
    if tok.type == tokenize.NAME and tok.string in names:
        tok = tok._replace(string="_mt_" + tok.string.lstrip("_"))
    res.append(tok)
code = tokenize.untokenize(res)
code = code.replace("hashlib.", "_mt_hashlib.").replace("os.environ", "_mt_os.environ").replace(
    "os.path", "_mt_os.path").replace("os.makedirs", "_mt_os.makedirs")
assert "_mt_mt_" not in code and "_mt_ms_" not in code
for bad in ("dequantize", "sys.", "LOCAL0", "NLOCAL"):
    assert not re.search(r"\b" + re.escape(bad) + r"(?!\w)", code.replace("_mt_LOCAL0", "").replace("_mt_NLOCAL", "")) \
        or bad in ("LOCAL0", "NLOCAL"), bad
header = '''

# ============================================================================ LAB r7: MoE r14_fm kernels (_mt_; lab only)
# Snapshot of problems/moe_w4a16/cand_r14_fm.py (sha256 %s): CUDA source + driver, every top-level name prefixed
# _mt_ (as r4/make_r8.py did for the layer's _ms_ block). Built and used only by the prepare-time lab below.
import hashlib as _mt_hashlib  # noqa: E402
import os as _mt_os  # noqa: E402

''' % hashlib.sha256(ms.encode()).hexdigest()[:16]

ct = open(CT).read()
ca = ct.index('CUDA_SRC = r"""')
cb = ct.index('"""', ca + 16) + 3
pa = ct.index('CPP_SRC = r"""')
pb = ct.index('"""', pa + 15) + 3
sa = ct.index("STAGES = [")
sb = ct.index("]\n", sa) + 2
ct_part = ("\n\n# ============================================================================ LAB r7: chain-tax kernels\n"
           "# h200/candidates/decode_layer/lab/chain_tax.py (sha256 %s), kernels unchanged.\n" % hashlib.sha256(ct.encode()).hexdigest()[:16]
           + "_CT_" + ct[ca:cb] + "\n_CT_" + ct[pa:pb] + "\n_CT_" + ct[sa:sb])

base = open(BASE).read()
tail = open(os.path.join(HERE, "lab_r7_tail.py")).read()
out = base.rstrip("\n") + "\n" + header + code + ct_part + tail
if PARTS:
    out += "\n\nLAB_PARTS = (%s,)\n" % ", ".join(repr(p) for p in PARTS.split(","))
    if PARTS == "moe":  # MoE alone: r14 build (~50 s on the judge) + measurements after a 164 s board prepare
        out += "LAB_R7_GUARD_S = 270.0\nLAB_MT_GENERIC = False\n"
open(OUT, "w").write(out)
print("wrote", OUT, len(out.splitlines()), "lines; renamed", len(names))
