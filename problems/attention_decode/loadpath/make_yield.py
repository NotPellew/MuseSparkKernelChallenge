#!/usr/bin/env python3
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "deep_lab.py").read_text()
if hashlib.md5(src.encode()).hexdigest() != "00c9d2959667281c43344e56e674646e":
    raise SystemExit("deep_lab md5 changed")
for old, new in [
    ('name=f"okc_attn_lpload{tag}_{arch}"', 'name=f"okc_attn_lpyield128{tag}_{arch}"'),
    ("#define OKC_YIELD 0", "#define OKC_YIELD 128"),
]:
    if src.count(old) != 1:
        raise SystemExit(f"anchor count {src.count(old)}: {old}")
    src = src.replace(old, new)
out = HERE / "yield128_lab.py"
out.write_text(src)
print(out, hashlib.md5(src.encode()).hexdigest())
