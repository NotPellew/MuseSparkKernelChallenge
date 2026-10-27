"""r10f = cand_r10_frozen_e.py (attention board) + the o12 C1 decode query fix (decode_layer/o12/c1_qsplit.py
patch_c1_cu_attn: q as a hi/lo E4M3 pair in the block-diagonal A rows, same mma count), optionally + variant P (--early:
the cp.async prologue before the query prep). Why: C1's decode error equals the reference's own E4M3-query error
(same q bytes), so it fails exactly where that error exceeds the bound's 0.15 cap: 1-3 in 20,000 inputs at B1 short
contexts (nearby shapes C1 serves); with hi/lo queries the error drops ~10x below the cap.
usage: python o12/make_r10f.py cand_r10_frozen_e.py <out.py> [--early]"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "decode_layer", "o12"))
from c1_qsplit import patch_c1_cu_attn, patch_c1_early_attn, rep  # noqa: E402

base_path, out_path = sys.argv[1:3]
early = "--early" in sys.argv
assert hashlib.md5(open(base_path, "rb").read()).hexdigest() == "ebc0f6f2eebacce8e1e2a306f565bd81", "base changed"
src = open(base_path).read()
head = "_C1_CU = r'''"
assert src.count(head) == 1
i = src.index(head) + len(head)
j = src.index("'''", i)
cu = patch_c1_cu_attn(src[i:j])
if early:
    cu = patch_c1_early_attn(cu)
src = src[:i] + cu + src[j:]
src = rep(src, '_C1 = {"mod": None, "err": None}\n',
          '_C1 = {"mod": None, "err": None}\nC1_QSPLIT = True  # o12: C1 decode q = hi + lo E4M3 (finer than E4M3)'
          + ('; + cp.async prologue before the query prep' if early else '') + '\n')
src = rep(src, """TUNE (check runs only): at import, time candidate configs""", """r10f (o12/make_r10f.py): C1's decode queries as a hi/lo E4M3 pair (hi = e4m3(32 q), lo = e4m3(32 q - hi)) in the A rows
that were the block-diagonal zeros (same mma count, ~8 significant bits instead of E4M3's 4): C1's error was the
reference's own E4M3-query error, which exceeds the bound's 0.15 cap on ~1e-4 of short-context batch-1 inputs.""" + (
    " + the C1 decode cp.async prologue issued before the query prep." if early else "") + """

TUNE (check runs only): at import, time candidate configs""")
open(out_path, "w").write(src)
print("wrote", out_path, hashlib.md5(src.encode()).hexdigest())
