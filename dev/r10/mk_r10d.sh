#!/usr/bin/env bash
# Freeze r10_d = r10_c (lzk/lskc tables + LT frozen) + zg (kernels + lean frozen dispatch) with a ZG_TABLE.
# usage: bash dev/r10/mk_r10d.sh "<ZG_TABLE dict literal>" [out=cand_r10_d.py]
set -eu
cd "$(dirname "$0")"
ZGT="$1"; OUT="${2:-cand_r10_d.py}"
LZK="{('pooler', 1): ('lzk', (2, 1, 0, 0)), ('pooler', 8): ('lzk', (0, 1, 0, 0)), ('pooler', 16): ('lzk', (5, 1, 0, 0)), ('pooler', 32): ('lzk', (39, 2, 1, 0)), ('qkv_gate', 1): ('lzk', (17, 3, 0, 0)), ('qkv_gate', 8): ('lzk', (17, 3, 0, 0)), ('unpooler', 16): ('lzk', (36, 1, 1, 0)), ('unpooler', 32): ('lzk', (39, 1, 1, 0))}"
LSKC="{('qkv_gate', 16): ('lskc', (138, 4, 0, 0))}"
LTF="{('pooler', 128): (1, (66, 21, 4, 2, 0, 3, 35, 0, 5)), ('pooler', 256): (0, (66, 135, 1, 0, 0, 2, 35, 0, 7)), ('qkv_gate', 128): (1, (66, 28, 4, 2, 0, 0, 35, 0, 4))}"
(cat lt_r10_lean.py; printf "\n\n# ======== appended: r10 FROZEN cuBLASLt algorithms (lab check 68a48925c9b84b19)\nLT_FROZEN = $LTF\n"; cat zg.py zg_int_lean.py; printf "\n\n# ======== appended: r10 FROZEN zg table (in-prepare A/B winners of the zg v3 lab)\nZG_TABLE = $ZGT\n") > _extra_d.py
python3 mk_r10.py "$OUT" --note "r10_c tables + LT frozen + zg frozen" --lzk "$LZK" --lskc "$LSKC" --extra _extra_d.py
python3 -c "import ast,sys; ast.parse(open('$OUT').read()); s=open('$OUT').read(); assert '_zg_sweep' not in s and 'ZG_TUNE' not in s and '_lt_sweep' not in s; print('PARSE_OK lean')"
