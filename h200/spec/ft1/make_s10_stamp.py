#!/usr/bin/env python3
"""FT-1: stamp lab copy of stack10 (LAB ONLY, never a submission) = stack10/cand_stack10.py + the stamp patches of
problems/decode_layer/stack/stamp/make_stamp.py in its 's9' form (stack10 = stack9 + V1z, so every s9 anchor applies
once; asserted). Same stamp layout as cand_s9_stamp.py, so stamp_drv.py / stamp_sum.py / ft1_stamps.py read it unchanged.
Builds: bfp = the s9 stamp build name (st9_..., same bfp source as stack9); MoE TINY (T <= 4) + OKC_DEBUG = the s9 stamp
build; TINY2 (T 5..8) = stack10's V1z build + OKC_DEBUG = NEW (the only new module); MID (T 9..16) = stack10's (no stamps).

  python3 h200/spec/ft1/make_s10_stamp.py    -> h200/spec/ft1/cand_s10_stamp.py
"""
import hashlib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STAMP = REPO / "problems/decode_layer/stack/stamp"
SRC = REPO / "problems/decode_layer/stack/stack10/cand_stack10.py"
SRC_MD5 = "1c7a451ee56156b7d8ca58f37b3cdf97"
MAKE_STAMP_MD5 = "84475f7ef81ca8df9c6cf346f444258c"
OUT = HERE / "cand_s10_stamp.py"


def main():
    assert hashlib.md5(SRC.read_bytes()).hexdigest() == SRC_MD5, "cand_stack10.py changed"
    ms = STAMP / "make_stamp.py"
    assert hashlib.md5(ms.read_bytes()).hexdigest() == MAKE_STAMP_MD5, "make_stamp.py changed"
    spec = importlib.util.spec_from_file_location("ft1_make_stamp", ms)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    patches = [(o, n) for o, n in m.PATCHES if "if (np_rtop) np_rr_route_warp" not in o]   # = make_stamp.main('s9')
    patches = [(o.replace("rw8e_dl_okc", "s9b_dl_okc"), n.replace("stm2_dl_okc", "st9_dl_okc")) for o, n in patches]
    patches.append((m.S9_ROUTE_OLD, m.S9_ROUTE_NEW))
    s = SRC.read_text()
    first, rest = s.split("\n", 1)
    assert first.startswith("# okc: problem=muse_decode_layer"), first
    s = first + "\n# STAMP LAB COPY of cand_stack10.py (h200/spec/ft1/make_s10_stamp.py): never submit\n" + rest
    for old, new in patches:
        n = s.count(old)
        assert n == 1, (n, old[:90])
        s = s.replace(old, new)
    OUT.write_text(s)
    print(f"wrote {OUT} ({len(patches)} patches) md5 {hashlib.md5(OUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
