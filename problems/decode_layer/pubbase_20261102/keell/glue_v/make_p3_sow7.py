"""keell/cand_keell_p3_sow7.py = keell/cand_keell_p3_sow6.py (68f7db0f) + exact-once patches V2, V4b, V5 (in this
order). Deterministic. Each patch set is imported from its own generator (one file per lever, each checked alone):
  V2   make_v2.py   -> cand_keell_p3_sow6_v2.py  (f5d5c02b): boundary 2 at T = 1..8 on the 8-CTA cluster kernel b2c
  V4b  make_v4b.py  -> cand_keell_p3_sow6_v4b.py (e5a61c7e): the route kernel in CUDA at T = 1..8 (aligned operands)
  V5   make_v5.py   -> cand_keell_p3_sow6_v5.py  (07473f23): v18 qkvbig / ol_projection for qkv / o at T = 128
The three touch disjoint code: V2 one dispatch line of _graft_after_attention; V4b the route branch of that function,
the FP32 router module (_ROUTER_FP32_CUDA / _router_fp32_ext) and two helpers appended after the last prepare; V5 a
section appended after V4b's helpers (its anchor here is V4b's last line, in the single files the same prepare block)
that wraps prepare and _rq_gemm. None touches MOE_CUDA_SRC, _moe or the MoE defines.

V6 slot (WGS Arm A from the MoE lane, problems/moe_w4a16/smallt_onelayout_20261102/make_p3_sow6_v6.py, OKC_WGSDAI):
its patches live only inside MOE_CUDA_SRC and add their own `#ifndef OKC_WGSDAI` default, so they apply to this file
unchanged. Default: NOT applied; the generator only asserts every V6 anchor matches exactly once inside MOE_CUDA_SRC
and nowhere else (clean slot). `--v6 --out NAME` applies them last, region-restricted as make_p3_sow6_v6.py does.

Usage: python3 -I make_p3_sow7.py [--check] [--v6 --out NAME]
"""
import argparse
import hashlib
import importlib.util
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_common  # noqa: E402
import make_v2  # noqa: E402
import make_v4b  # noqa: E402
import make_v5  # noqa: E402

V6_GEN = gen_common.KEELL.parents[2] / "moe_w4a16" / "smallt_onelayout_20261102" / "make_p3_sow6_v6.py"
V4B_TAIL = '''        raise RuntimeError(f"np_route launch failed: {rc}")
'''
STACK = [("V2", list(make_v2.PATCHES)),
         ("V4b", list(make_v4b.PATCHES)),
         ("V5", [(V4B_TAIL, V4B_TAIL + make_v5.block(), 1)])]


def load_v6():
    spec = importlib.util.spec_from_file_location("make_p3_sow6_v6_slot", V6_GEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.P["DAI"], mod.REGION


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--v6", action="store_true")
    ap.add_argument("--out", default="cand_keell_p3_sow7.py")
    a = ap.parse_args()
    if a.v6 and a.out == "cand_keell_p3_sow7.py":
        sys.exit("--v6 needs its own --out name")
    raw = gen_common.BASE.read_bytes()
    if hashlib.md5(raw).hexdigest() != gen_common.BASE_MD5:
        sys.exit("base md5 mismatch")
    s = raw.decode()
    for name, patches in STACK:
        for i, (old, new, want) in enumerate(patches):
            n = s.count(old)
            if n != want:
                sys.exit(f"{name} patch {i}: anchor matched {n} times (want {want}): {old[:80]!r}")
            s = s.replace(old, new)
    dai, region = load_v6()
    assert s.count(region[0]) == 1 and s.count(region[1]) == 1
    i0 = s.index(region[0]) + len(region[0])
    i1 = s.index(region[1], i0)
    head, src, tail = s[:i0], s[i0:i1], s[i1:]
    for j, (old, new, want) in enumerate(dai):
        if src.count(old) != want or s.count(old) != want:
            sys.exit(f"V6 slot not clean: anchor {j} matches {src.count(old)} in MOE_CUDA_SRC, {s.count(old)} in the file")
    applied = ["V2", "V4b", "V5"]
    if a.v6:
        for old, new, want in dai:
            src = src.replace(old, new)
        s = head + src + tail
        applied.append("V6")
    header = [
        f"NotPellew p3_sow7 (generator keell/glue_v/make_p3_sow7.py, 2026-11-03): parent keell/cand_keell_p3_sow6.py (md5",
        f"68f7db0f) + exact-once patches {','.join(applied)} in this order, each also built and checked alone: V2 (p3_sow6_v2,",
        "f5d5c02b) boundary 2 at T = 1..8 on the 8-CTA cluster kernel b2c; V4b (p3_sow6_v4b, e5a61c7e) the route kernel in",
        "CUDA at T = 1..8; V5 (p3_sow6_v5, 07473f23) Nathen Fernandes' v18 qkvbig / ol_projection (MIT, notice in the V5",
        "section) for the qkv / o GEMMs at T = 128." + (" V6: WGS Arm A (OKC_WGSDAI) in MOE_CUDA_SRC." if a.v6 else
                                                        " V6 slot (WGS Arm A, OKC_WGSDAI in MOE_CUDA_SRC): not applied."),
    ]
    first, rest = s.split("\n", 1)
    assert first == "# okc: problem=muse_decode_layer"
    out_text = first + "\n" + "".join("# " + h + "\n" for h in header) + rest
    data = out_text.encode()
    if len(data) >= gen_common.SIZE_LIMIT:
        sys.exit(f"size {len(data)}")
    out = gen_common.KEELL / a.out
    md5 = hashlib.md5(data).hexdigest()
    if a.check:
        print(out.name, md5, len(data), "patches:", ",".join(applied), "(not written)")
        return
    if out.exists() and out.read_bytes() != data:
        sys.exit(f"{out} exists with different content; refusing to overwrite")
    out.write_bytes(data)
    print(out.name, md5, len(data), "patches:", ",".join(applied))


if __name__ == "__main__":
    main()
