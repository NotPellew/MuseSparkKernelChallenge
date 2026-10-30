#!/usr/bin/env python3
"""Tests of phase_shapes.py (the ncu shape selection of the phase pass). CPU only. Run via test_ftlib.py or alone."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_shapes as ps  # noqa: E402

LIST = """ 0  w46   floor      40.0 us  batch=1 layer=sliding load=decode 1
 1  w16   floor      44.2 us  batch=1 layer=full load=decode 1
 2  w46   floor      76.7 us  batch=16 layer=sliding load=decode 16
 3  w16   floor     137.5 us  batch=16 layer=full load=decode 16
 4  w46   floor      84.5 us  batch=32 layer=sliding load=decode 32
 5  w16   floor     208.1 us  batch=32 layer=full load=decode 32
"""


def krows(spec):
    return [{"shape_idx": str(i), "kernel": k} for i, ks in spec.items() for k in ks]


def run():
    fails = []

    def check(c, m):
        if not c:
            fails.append(m)
            print("FAIL", m)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "list.txt"
        p.write_text(LIST)
        shapes = ps.read_list(p)
        check(len(shapes) == 6 and shapes[3]["floor"] == 137.5 and shapes[1]["weight"] == 16.0, "read_list")
        # base: smallest 40.0 (0), lower median of 6 = 3rd smallest 76.7 (2), largest 208.1 (5)
        check(ps.base_shapes(shapes) == [0, 2, 5], "base smallest / median / largest")
        check(ps.select(shapes, None, {})[0] == [0, 2, 5], "no kernels_n -> base only")
        check(ps.family("void lsk::lsk_kernel<(int)1, (bool)0>(const uint4 *, int)") == "lsk::lsk_kernel", "family template")
        check(ps.family("rk::rk_zero(float4 *, int)") == "rk::rk_zero" and ps.family("_skinny_kernel") == "_skinny_kernel", "family plain")
        check(not ps.is_kernel("[CUDA memset]") and not ps.is_kernel("spin_kernel") and ps.is_kernel("_skinny_kernel"), "is_kernel")
        k = krows({0: ["void a<1>(int)", "[CUDA memset]"], 1: ["void a<1>(int)", "void full_attn<2>(int)"], 2: ["void a<2>(int)"],
                   3: ["void a<1>(int)", "void full_attn<3>(int)", "void comb(int)"], 4: ["void a<2>(int)"], 5: ["void a<4>(int)"]})
        sel, log = ps.select(shapes, k, {})
        # family: a / full_attn / comb; base covers a; shape 3 covers 2 new (full_attn, comb) -> one extra shape
        check(sel == [0, 2, 3, 5], f"family cover {sel}")
        sel_i, _ = ps.select(shapes, k, {}, "inst")
        # inst: base covers a<1>, a<2>, a<4>; uncovered full_attn<2> (1), full_attn<3> + comb (3) -> 3 first, then 1
        check(sel_i == [0, 1, 2, 3, 5], f"inst cover {sel_i}")
        # tie-break: two shapes add the same count -> larger weight x span wins
        k2 = krows({0: ["x"], 1: ["y"], 2: ["x"], 3: ["y"], 4: ["x"], 5: ["x"]})
        sel2, _ = ps.select(shapes, k2, {1: 10.0, 3: 50.0})
        check(sel2 == [0, 2, 3, 5], f"tie-break weight x span {sel2}")
        sel3, log3 = ps.select(shapes, krows({0: ["x"], 2: ["x"], 5: ["x"]}), {})
        check(sel3 == [0, 2, 5] and any("without kernels" in line for line in log3), "missing shapes logged")
        bad = Path(td) / "bad.txt"
        bad.write_text("garbage line\n")
        try:
            ps.read_list(bad)
            check(False, "bad list must exit")
        except SystemExit:
            pass
    return fails


if __name__ == "__main__":
    f = run()
    print("TEST_PHASE_SHAPES", "FAIL %d" % len(f) if f else "OK")
    sys.exit(1 if f else 0)
