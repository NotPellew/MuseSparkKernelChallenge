"""Dispatch fix after judge d311b8ff (SOW wins at bs1, loses at bs8): SOW only at M <= 3. One exact-once constant edit
plus a header line per file; parents are not overwritten. Deterministic. Run: python3 -I make_dispatch_fix.py

  problems/moe_w4a16/smallt_onelayout_20261102/cand_sow8_v1.py (02e52881)  -> cand_sow1_v1.py   (SOW_MAX_M 8 -> 3)
  problems/decode_layer/pubbase_20261102/trx/cand_trx_p2_sow.py (0b3ba952)  -> trx/cand_trx_p2_sowle3.py   (SOW_MAX_T 8 -> 3)
  problems/decode_layer/pubbase_20261102/keell/cand_keell_p3_sow.py (e3c3e1ff) -> keell/cand_keell_p3_sowle3.py

Threshold basis (CLAIMED model, MEASURED inputs): judge ratios at bs1 / bs8 (base 1c51e51c: 2.010 / 1.966; SOW
d311b8ff: 2.594 / 1.792) on a common SGLang time (78.84 / 146.68 us), and the simulated mean distinct local experts
per M under the reference routing (2.53 3.90 4.81 5.78 6.53 7.38 7.90 8.48 for M = 1..8): WGS = 24.2 + 5.95 n,
SOW = 8.5 + 8.66 n, crossover n = 5.8, i.e. M = 4 is a tie and M <= 3 is a predicted SOW win.
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
DEC = HERE.parents[1] / "decode_layer" / "pubbase_20261102"
JOBS = [
    (HERE / "cand_sow8_v1.py", "02e52881bb595e0d2dee904410b5e930", HERE / "cand_sow1_v1.py",
     "SOW_MAX_M = 8\n", "SOW_MAX_M = 3\n", "# okc: problem=muse_moe_w4a16\n"),
    (DEC / "trx" / "cand_trx_p2_sow.py", "0b3ba952787dd4547f33715d991f94dc", DEC / "trx" / "cand_trx_p2_sowle3.py",
     "SOW_MAX_T = 8\n", "SOW_MAX_T = 3\n", "# okc: problem=muse_decode_layer\n"),
    (DEC / "keell" / "cand_keell_p3_sow.py", "e3c3e1ffe4c1778370b986074bd67ca1", DEC / "keell" / "cand_keell_p3_sowle3.py",
     "SOW_MAX_T = 8\n", "SOW_MAX_T = 3\n", "# okc: problem=muse_decode_layer\n"),
]
NOTE = ("# NotPellew dispatch fix (make_dispatch_fix.py, 2026-11-02): SOW only at T <= 3 (judge d311b8ff: SOW wins at\n"
        "# T = 1, loses at T = 8; cost model crossover about T = 4). Parent md5 {md5}; the only other change is this constant.\n")


def main():
    for src, md5, dst, old, new, first in JOBS:
        raw = src.read_bytes()
        if hashlib.md5(raw).hexdigest() != md5:
            sys.exit(f"{src.name}: md5 mismatch")
        text = raw.decode()
        if text.count(old) != 1 or not text.startswith(first):
            sys.exit(f"{src.name}: anchor count {text.count(old)}")
        out = first + NOTE.format(md5=md5[:8]) + text[len(first):].replace(old, new)
        if dst.exists() and dst.read_text() != out:
            sys.exit(f"{dst} exists with different content; refusing to overwrite")
        dst.write_text(out)
        print(dst.relative_to(HERE.parents[2]), hashlib.md5(out.encode()).hexdigest(), len(out.encode()))


if __name__ == "__main__":
    main()
