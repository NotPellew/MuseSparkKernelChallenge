"""Shared machinery for the glue-variant generators (keell/glue_v/make_v*.py). Deterministic.

Each variant = keell/cand_keell_p3_sow6.py (md5 68f7db0f) + exact-once text patches + a header block after line 1.
"""
import hashlib
import pathlib
import sys

KEELL = pathlib.Path(__file__).resolve().parents[1]
BASE = KEELL / "cand_keell_p3_sow6.py"
BASE_MD5 = "68f7db0ff4729299fe171d0c05437820"
SIZE_LIMIT = 1_000_000


def build(patches, header, out_name, check_only=False):
    """patches: list of (old, new, expected_count). header: list of comment lines (without '# ')."""
    raw = BASE.read_bytes()
    if hashlib.md5(raw).hexdigest() != BASE_MD5:
        sys.exit("base md5 mismatch")
    s = raw.decode()
    for i, (old, new, want) in enumerate(patches):
        n = s.count(old)
        if n != want:
            sys.exit(f"patch {i}: anchor matched {n} times (want {want}): {old[:90]!r}")
        s = s.replace(old, new)
    first, rest = s.split("\n", 1)
    assert first == "# okc: problem=muse_decode_layer"
    out_text = first + "\n" + "".join("# " + h + "\n" for h in header) + rest
    data = out_text.encode()
    if len(data) >= SIZE_LIMIT:
        sys.exit(f"size {len(data)} >= {SIZE_LIMIT}")
    out = KEELL / out_name
    md5 = hashlib.md5(data).hexdigest()
    if check_only:
        print(out.name, md5, len(data), "(not written)")
        return out_text
    if out.exists() and out.read_bytes() != data:
        sys.exit(f"{out} exists with different content; refusing to overwrite")
    out.write_bytes(data)
    print(out.name, md5, len(data))
    return out_text
