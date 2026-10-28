#!/usr/bin/env python3
"""Generate the dynamic-scheduler preflight variant from the research lab."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "deep_lab.py").read_text()
if hashlib.md5(src.encode()).hexdigest() != "00c9d2959667281c43344e56e674646e":
    raise SystemExit("deep_lab md5 changed")
for old, new in [
    ('name=f"okc_attn_lpload{tag}_{arch}"', 'name=f"okc_attn_lpdynamic{tag}_{arch}"'),
    ("#define OKC_CONT 0", "#define OKC_CONT 1"),
    ("#define OKC_DYN 0", "#define OKC_DYN 1"),
]:
    if src.count(old) != 1:
        raise SystemExit(f"anchor {old!r} count {src.count(old)}")
    src = src.replace(old, new)
out = HERE / "dynamic_lab.py"
out.write_text(src)
print(out, hashlib.md5(src.encode()).hexdigest())
unr = src.replace('name=f"okc_attn_lpdynamic{tag}_{arch}"', 'name=f"okc_attn_lpdynu1{tag}_{arch}"')
if unr.count("#define OKC_UNR8 2") != 1:
    raise SystemExit("UNR8 anchor missing")
unr = unr.replace("#define OKC_UNR8 2", "#define OKC_UNR8 1")
out = HERE / "dynamic_unr1_lab.py"
out.write_text(unr)
print(out, hashlib.md5(unr.encode()).hexdigest())
