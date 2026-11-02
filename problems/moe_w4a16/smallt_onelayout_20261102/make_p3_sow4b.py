"""keell/cand_keell_p3_sow4b.py = keell/cand_keell_p3_sow2.py (a60ebd60, no L2) + the same exact-once patch C1 as
make_p3_sow4.py (imported from there, byte for byte): the WGS MoE uses its b4 build (single-pass column-parallel final) at
4 <= T <= 32 instead of 16 < T <= 32. Deterministic. Built because p3_sow3 (L2) measured worse at d1 (judge def91bed);
this is the C1 file without L2.

Usage: python3 -I make_p3_sow4b.py [--skip C1] [--out NAME]
"""
import argparse
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_p3_sow4 as C1SRC  # noqa: E402  (the patch text lives there)

DEC = C1SRC.DEC
BASE = DEC / "cand_keell_p3_sow2.py"
BASE_MD5 = "a60ebd60e0ebb5f96bf2a3aa45cb5f0d"
P = {"C1": C1SRC.P["C1"]}
ORDER = ["C1"]
HEADER = [
    "NotPellew p3_sow4b (generator problems/moe_w4a16/smallt_onelayout_20261102/make_p3_sow4b.py, 2026-11-02): parent",
    "keell/cand_keell_p3_sow2.py (md5 a60ebd60, no L2) + exact-once patch {applied} (the text of make_p3_sow4.py): the WGS",
    "MoE uses its b4 build (single-pass column-parallel final) at 4 <= T <= 32 instead of 16 < T <= 32. Dispatch only.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", default="")
    ap.add_argument("--out", default="cand_keell_p3_sow4b.py")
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
