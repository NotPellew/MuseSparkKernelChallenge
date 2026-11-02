#!/usr/bin/env python3
"""Generate cand_keell_p2.py from cand_keell_p.py (md5 f1d6e029069fe3278576d3658e0f8147).
Fixes G3 blockers B1 (BF16 atomic split-K) and B2 (BF16 TMA reduce-add split-K). See FIXES_v2.md."""
import hashlib, sys, os
d = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(d, "cand_keell_p.py"), "rb").read()
assert hashlib.md5(src).hexdigest() == "f1d6e029069fe3278576d3658e0f8147"
s = src.decode()

def sub(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:60])
    s = s.replace(old, new)

# B1a: no judge-proven / forced uk-s4x pick (BF16 red.add split-K unpooler)
sub('    FORCE_GX = {("unpooler", 8)}\n',
    '    FORCE_GX = set()  # p2/B1: uk-s4x (BF16 red.global.add split-K) removed; no forced gx pick\n')
sub('    PROVEN_GX = {("unpooler", 1): "uk-s4x", ("unpooler", 8): "uk-s4x",\n                 ("router", 8)',
    '    PROVEN_GX = {("router", 8)')
# B1b: drop every non-router GXP entry that reduces split-K via red.add (V bits 26-29) before GVI/bake
sub('    GVI = list(dict.fromkeys(_gvinst() + [_gxinst(g, v, bm)',
    '    # p2/B1: BF16 packed red.add of split-K partials (reda2) is a lower-precision reduction; only the FP32 router red.add stays.\n'
    '    GXP = [_e for _e in GXP if _e[1] == "router" or not (_e[4] >> 26) & 15]\n'
    '    GVI = list(dict.fromkeys(_gvinst() + [_gxinst(g, v, bm)')
# B2: no RS128 / RS32 (BF16-packed partials reduced by cp.reduce.async.bulk.tensor add)
sub('    RQ = True\n    _rqthr = []\n', '    RQ = False  # p2/B2: RS128/RS32 pack split-K partials to BF16 before TMA reduce-add -> not built\n    _rqthr = []\n')
open(os.path.join(d, "cand_keell_p2.py"), "w").write(s)
print(hashlib.md5(s.encode()).hexdigest())
