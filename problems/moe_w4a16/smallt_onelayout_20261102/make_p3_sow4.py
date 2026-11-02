"""keell/cand_keell_p3_sow4.py = keell/cand_keell_p3_sow3.py (5364115c) + one exact-once patch C1. Deterministic.

  C1  The WGS MoE runs its b4 build (OKC_B4FIN: column-parallel single-pass final from fixed-order sum-of-squares
      partials) at 4 <= T <= 32 instead of 16 < T <= 32; T <= 3 stays SOW (or main where SOW is not installed), T > 32
      stays main. Dispatch only: the b4 build is already compiled at every prepare (_moe(32, st)) and runs d32 in this
      file. Same kernel family (MOE_DEFINES with -DOKC_WGS=1), same single WGS bank (w[12], w[13]; the launcher checks
      it), same moe_fused<false> instance below OKC_BIGM = 64. Numerics: the b4 epilogue's partials are formed from the
      value it stores in ybuf, bf16(GEMM2 * global scale) * bf16(1 + w) in FP32 (BF16 boundary kept); the final is
      sum_s w_s * rsqrt(ss / 4096 + 1e-8) * y_s as in main (only the FP32 order of the row sum of squares differs).
      Reason (WGS_FIXEDCOST_NOTE.md item 7): main's final is two passes on one CTA per token (y read twice);
      b4 spreads 4 T (token, 1024-column) items over the grid with one y read. b4 was limited to 16 < T <= 32 only
      because keell's tiny / mid builds ran T <= 16, which p3 removed (one layout).

Usage: python3 -I make_p3_sow4.py [--skip C1] [--out NAME]
"""
import argparse
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
DEC = HERE.parents[1] / "decode_layer" / "pubbase_20261102" / "keell"
BASE = DEC / "cand_keell_p3_sow3.py"
BASE_MD5 = "5364115c3a5386315ac479f953872fe9"

P = {}  # name -> list of (old, new, expected_count)
P["C1"] = [
    ("""    key = 'b4' if M is not None and 16 < M <= 32 else 'main'
    if key not in state['ma_ext']:
        defs = tuple(MOE_DEFINES) + (('-DOKC_B4FIN=1',) if key == 'b4' else ())
""",
     """    # NotPellew C1 (make_p3_sow4.py): b4 (single-pass column-parallel final) at 4 <= T <= 32 (was 16 < T <= 32)
    key = 'b4' if M is not None and 4 <= M <= 32 else 'main'
    if key not in state['ma_ext']:
        defs = tuple(MOE_DEFINES) + (('-DOKC_B4FIN=1',) if key == 'b4' else ())
""", 1),
]
ORDER = ["C1"]
HEADER = [
    "NotPellew p3_sow4 (generator problems/moe_w4a16/smallt_onelayout_20261102/make_p3_sow4.py, 2026-11-02): parent",
    "keell/cand_keell_p3_sow3.py (md5 5364115c) + exact-once patch {applied}: the WGS MoE uses its b4 build (single-pass",
    "column-parallel final) at 4 <= T <= 32 instead of 16 < T <= 32. Dispatch only; same WGS bank and kernel family.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", default="")
    ap.add_argument("--out", default="cand_keell_p3_sow4.py")
    args = ap.parse_args()
    skip = {s for s in args.skip.split(",") if s}
    bad = skip - set(ORDER)
    if bad:
        sys.exit(f"unknown patch names {bad}")
    raw = BASE.read_bytes()
    if hashlib.md5(raw).hexdigest() != BASE_MD5:
        sys.exit("base md5 mismatch")
    s = raw.decode()
    applied = []
    for name in ORDER:
        if name in skip:
            continue
        for old, new, want in P[name]:
            n = s.count(old)
            if n != want:
                sys.exit(f"patch {name}: anchor matched {n} times (want {want}): {old[:70]!r}")
            s = s.replace(old, new)
        applied.append(name)
    first, rest = s.split("\n", 1)
    assert first == "# okc: problem=muse_decode_layer"
    hdr = "".join("# " + h.format(applied=",".join(applied) or "(none)") + "\n" for h in HEADER)
    out_text = first + "\n" + hdr + rest
    out = DEC / args.out
    if out.exists() and out.read_text() != out_text:
        sys.exit(f"{out} exists with different content; refusing to overwrite")
    out.write_text(out_text)
    print(out.name, hashlib.md5(out_text.encode()).hexdigest(), len(out_text.encode()), "patches:", ",".join(applied))


if __name__ == "__main__":
    main()
