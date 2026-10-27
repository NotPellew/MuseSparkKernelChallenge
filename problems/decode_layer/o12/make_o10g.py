"""o10g = o10f (plain or cz twin) + the C1 decode query-precision fix (o12/c1_qsplit.py): C1's decode QK carries each
query as a hi/lo E4M3 pair in the A rows that were the block-diagonal zeros (same mma count), so its queries are
~8 significant bits instead of E4M3's 4. Root cause it removes (NOTES ROUND 12): KEEP failures of the routing check
at short-context B32/B33 full-attention shapes (1 in ~800 inputs) are E4M3 query-rounding noise (router-score
perturbation D_t p99 ~0.04 > KEEP_TOL 0.03); C1's arithmetic is otherwise exact to its intended numerics.
Nothing else changes: same kernels, plans, prepare logic and budget (the C1 / csl2 builds compile the same amount of
code; their load_inline names change with the source hash).
usage: python o12/make_o10g.py <cand_o10f_cz_frozen.py | cand_o10f_frozen.py> <out.py>"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c1_qsplit import patch_c1_cu, rep  # noqa: E402

BASES = {"7990f97308560eac0df84724f2373a38": "cz", "ef09f70835b34d425ddeaa28e623c36e": "plain"}
base_path, out_path = sys.argv[1:3]
kind = BASES.get(hashlib.md5(open(base_path, "rb").read()).hexdigest())
assert kind, "base is not cand_o10f_cz_frozen.py / cand_o10f_frozen.py"
src = open(base_path).read()

head = "_C1_CU = r'''"
i = src.index(head) + len(head)
j = src.index("'''", i)
assert src.count(head) == 1
src = src[:i] + patch_c1_cu(src[i:j]) + src[j:]

src = rep(src, '''# ============================================================================ C1 attention (round 2)
# The attention track's CUDA decode kernel (problems/attention_decode/cand_c1.py, verified by check
# ae957740b3a744d3 at 1.469x; source pinned verbatim below). Same contract as K1: qkv [B, L, 2304] in,''',
          '''# ============================================================================ C1 attention (round 2)
# The attention track's CUDA decode kernel (problems/attention_decode/cand_c1.py, verified by check
# ae957740b3a744d3 at 1.469x; source pinned below with the o12 decode query fix: q as a hi/lo E4M3 pair in the
# block-diagonal A rows, o12/c1_qsplit.py). Same contract as K1: qkv [B, L, 2304] in,''')
src = rep(src, "C1_COUNTERS = 1 << 20\n", "C1_COUNTERS = 1 << 20\nC1_QSPLIT = True  # o12: decode q = hi + lo E4M3 (finer than E4M3)\n")
src = rep(src, '''Frozen: TUNE = False uses the plans of check 992e125e98454438's in-prepare sweep (DEFAULT_PLANS below).
''', '''Round o10g (o12/make_o10g.py): o10f + C1's decode queries as a hi/lo E4M3 pair (hi = e4m3(32 q), lo = e4m3(32 q -
hi)) in the A rows that were the block-diagonal zeros: same mma count, ~8 significant bits per query instead of 4.
E4M3 query noise moved the router scores by up to ~0.045 at short-context B32/B33 full-attention inputs, past the
routing check's fixed 0.03 keep tolerance about once in 800 inputs; the split cuts that perturbation ~10x.

Frozen: TUNE = False uses the plans of check 992e125e98454438's in-prepare sweep (DEFAULT_PLANS below).
''')
open(out_path, "w").write(src)
print("wrote", out_path, kind, hashlib.md5(src.encode()).hexdigest())
