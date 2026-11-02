"""Phase A knob arms on the single-layout WGS MoE (keell portable base). Deterministic generator.

Each arm is the base file with constant/dispatch edits only; every anchor must match exactly once.
Run: python3 -I make_phaseA.py   (CPU only; reads the base, writes cand_pa*.py beside this script)
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
BASE = HERE.parents[0] / "pubbase_20261102" / "keell" / "cand_keell_p.py"
BASE_MD5 = "4e48974e59cfeb27bda5ba43813d6986"


def sub1(text, old, new, what):
    n = text.count(old)
    if n != 1:
        sys.exit(f"anchor '{what}' matched {n} times (need exactly 1)")
    return text.replace(old, new)


def header(text, lines):
    first, rest = text.split("\n", 1)
    assert first == "# okc: problem=muse_moe_w4a16"
    return first + "\n" + "".join(f"# {ln}\n" for ln in lines) + rest


def main():
    raw = BASE.read_bytes()
    md5 = hashlib.md5(raw).hexdigest()
    if md5 != BASE_MD5:
        sys.exit(f"base md5 {md5} != {BASE_MD5}")
    base = raw.decode()

    # PA1: no weight-ring pacing at M <= 16 (the st1/wp2s pacing was tuned only where WGS ran, M 17..64).
    pa1 = sub1(base,
               "      if (n >= 2 && p.M <= 64) { const int pn = n - 2;",
               "      if (n >= 2 && p.M > 16 && p.M <= 64) { const int pn = n - 2;  // smallt PA1: unpaced at M <= 16\n"
               "        ",
               "pacing condition")
    pa1 = header(pa1, [
        "smallt_onelayout_20261102 PA1 (team NotPellew): base cand_keell_p.py md5 4e48974e; only change:",
        "the WGS weight producer no longer paces stage n behind stage n-2 at M <= 16 (still paced at 17..64).",
        "Same single WGS layout, same kernel and module count; generator make_phaseA.py.",
    ])
    out = HERE / "cand_pa1_nopace16.py"
    out.write_text(pa1)
    print(out.name, hashlib.md5(pa1.encode()).hexdigest())


if __name__ == "__main__":
    main()
