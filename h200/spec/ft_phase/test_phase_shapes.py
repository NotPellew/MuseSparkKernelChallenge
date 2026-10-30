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
        sel, log = ps.select(shapes, k, {}, "family")
        # family: a / full_attn / comb; base covers a; shape 3 covers 2 new (full_attn, comb) -> one extra shape
        check(sel == [0, 2, 3, 5], f"family cover {sel}")
        sel_i, _ = ps.select(shapes, k, {}, "inst")
        # inst: base covers a<1>, a<2>, a<4>; uncovered full_attn<2> (1), full_attn<3> + comb (3) -> 3 first, then 1
        check(sel_i == [0, 1, 2, 3, 5], f"inst cover {sel_i}")
        # tie-break: two shapes add the same count -> larger weight x span wins
        k2 = krows({0: ["x"], 1: ["y"], 2: ["x"], 3: ["y"], 4: ["x"], 5: ["x"]})
        sel2, _ = ps.select(shapes, k2, {1: 10.0, 3: 50.0}, "family")
        check(sel2 == [0, 2, 3, 5], f"tie-break weight x span {sel2}")
        sel3, log3 = ps.select(shapes, krows({0: ["x"], 2: ["x"], 5: ["x"]}), {}, "family")
        check(sel3 == [0, 2, 5] and any("without kernels" in line for line in log3), "missing shapes logged")
        # MIX=time (KernelLab zzc F1): key weight = shape weight x excl_us; base [0, 2, 5] covers a<1> / a<2> / a<4>
        t = [{"shape_idx": str(i), "kernel": k, "excl_us": str(e)} for i, k, e in
             [(0, "void a<1>(int)", 10), (1, "void b<1>(int)", 100), (2, "void a<2>(int)", 10), (3, "void c<1>(int)", 1),
              (4, "void b<2>(int)", 5), (5, "void a<4>(int)", 10), (5, "[CUDA memset]", 50)]]
        # weights 46 / 16: a<1> 460, b<1> 1600, a<2> 460, c<1> 16, b<2> 230, a<4> 160 -> total 2926, base 1080 (36.9 %)
        st, lt = ps.select(shapes, t, {})
        check(st == [0, 1, 2, 3, 5], f"time default 90 %: shape 1 (+1600 -> 91.6 %) then family fill c (3) {st}")
        check(any(line.startswith("COVERED 92.1 %") for line in lt), f"time covered log {[l for l in lt if l.startswith('COVERED')]}")
        st2, _ = ps.select(shapes, t, {}, "time", cover=0.95)
        check(st2 == [0, 1, 2, 3, 4, 5], f"time 95 %: + shape 4 (b<2>) {st2}")
        st3, lt3 = ps.select(shapes, t, {}, "time", max_shapes=3)
        check(st3 == [0, 1, 2, 3, 5] and any("family fill" in line for line in lt3), f"time cap 3: only the family fill (b via 1, c via 3) {st3}")
        st4, lt4 = ps.select(shapes, k, {}, "time")
        check(st4 == [0, 2, 3, 5] and any("falling back to mix=family" in line for line in lt4), f"time without excl_us -> family {st4}")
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
