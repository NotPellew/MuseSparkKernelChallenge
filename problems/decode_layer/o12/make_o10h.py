"""o10h = o10g + a C1 decode speed variant measured by LABH (check G-4, o12/cand_o10g_lab3.py): --fold (exp2 scale in one
FMA, o12/c1_qsplit.patch_c1_fold) and / or --early (cp.async prologue before the query prep, patch_c1_early).
usage: python o12/make_o10h.py <cand_o10g_cz_frozen.py | cand_o10g_frozen.py> <out.py> [--fold] [--early]"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c1_qsplit import patch_c1_early, patch_c1_fold, rep  # noqa: E402

BASES = {"ed7c6af77cb06c3e2989f3df991f32c7": "cz", "1ea3c937323add87508fd455735f7acb": "plain"}
base_path, out_path = sys.argv[1:3]
fold, early = "--fold" in sys.argv, "--early" in sys.argv
assert fold or early
kind = BASES.get(hashlib.md5(open(base_path, "rb").read()).hexdigest())
assert kind, "base is not cand_o10g_cz_frozen.py / cand_o10g_frozen.py"
src = open(base_path).read()
head = "_C1_CU = r'''"
i = src.index(head) + len(head)
j = src.index("'''", i)
cu = src[i:j]
if fold:
    cu = patch_c1_fold(cu)
if early:
    cu = patch_c1_early(cu)
src = src[:i] + cu + src[j:]
what = " + ".join(x for x, on in (("the exp2 scale folded into one FMA", fold), ("the cp.async prologue issued before the query prep", early)) if on)
src = rep(src, "C1_QSPLIT = True  # o12: decode q = hi + lo E4M3 (finer than E4M3)\n",
          f"C1_QSPLIT = True  # o12: decode q = hi + lo E4M3 (finer than E4M3); o10h: {what}\n")
src = rep(src, '''Frozen: TUNE = False uses the plans of check 992e125e98454438's in-prepare sweep (DEFAULT_PLANS below).
''', f'''Round o10h (o12/make_o10h.py): o10g + C1 decode {what} (LABH check G-4 in-prepare A/B).

Frozen: TUNE = False uses the plans of check 992e125e98454438's in-prepare sweep (DEFAULT_PLANS below).
''')
open(out_path, "w").write(src)
print("wrote", out_path, kind, hashlib.md5(src.encode()).hexdigest())
