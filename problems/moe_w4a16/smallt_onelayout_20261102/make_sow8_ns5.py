"""cand_sow8_ns5.py = cand_sow8_v1.py (02e52881) with SOW_NS 3 -> 5 (weight ring slots), nothing else. Deterministic.
Purpose: the bs8 row of one MoE judge check measures the ring-depth effect directly (SOW at M <= 8 as in d311b8ff).
Shared memory per CTA at NS = 5: 1024 + 5 x 35840 (SC6) + sizeof(Ctl) = about 200 KB (plain PRMT 205 KB) < 227 KB.
Run: python3 -I make_sow8_ns5.py"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
src, md5 = HERE / "cand_sow8_v1.py", "02e52881bb595e0d2dee904410b5e930"
dst = HERE / "cand_sow8_ns5.py"
raw = src.read_bytes()
if hashlib.md5(raw).hexdigest() != md5:
    sys.exit("parent md5 mismatch")
text = raw.decode()
old = "SOW_NS = 3            # weight ring slots"
if text.count(old) != 1:
    sys.exit("anchor")
first = "# okc: problem=muse_moe_w4a16\n"
assert text.startswith(first)
note = ("# NotPellew make_sow8_ns5.py (2026-11-02): cand_sow8_v1.py (02e52881) with SOW_NS 3 -> 5 (SOW weight ring slots);\n"
        "# the only other change is this comment. Measures SOW's bs8 ring-depth effect.\n")
out = first + note + text[len(first):].replace(old, "SOW_NS = 5            # weight ring slots")
if dst.exists() and dst.read_text() != out:
    sys.exit("refusing to overwrite a different file")
dst.write_text(out)
print(dst.name, hashlib.md5(out.encode()).hexdigest(), len(out.encode()))
