#!/usr/bin/env python3
"""SASS (machine code) size per kernel: the lab measured instruction-fetch cost (32 KB ~ +2 us, 128 KB ~ +31 us on
first launch), so big kernels matter. Reads .cubin files directly (ELF .text.<kernel> sections, no tools needed)
and .so / other binaries via `cuobjdump -elf` section listing when available.

usage: python h200/sass_sizes.py DIR_OR_FILE [...] [--csv out.csv] [--min-kb 0] [--warm] [--names-from ncu.csv]
  default DIR: ~/.triton/cache (all Triton kernels compiled on this machine)
  --warm        scan the warm caches: $TRITON_CACHE_DIR or ~/.triton/cache, $TORCH_EXTENSIONS_DIR or
                ~/.cache/torch_extensions, and load_inline build dirs directly under the temp dir
  --names-from  keep only kernels whose name appears in this ncu CSV export (Kernel Name column)
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path


def elf_text_sections(data: bytes) -> dict[str, int]:
    """{kernel: bytes} from an ELF64 image (sections named .text.<kernel>)."""
    if data[:4] != b"\x7fELF" or data[4] != 2:
        return {}
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    if shoff == 0 or shnum == 0 or shoff + shnum * shentsize > len(data):
        return {}

    def sh(i):
        base = shoff + i * shentsize
        name, typ, flags, addr, off, size = struct.unpack_from("<IIQQQQ", data, base)
        return name, typ, off, size

    _, _, stroff, strsize = sh(shstrndx)
    strtab = data[stroff:stroff + strsize]
    out = {}
    for i in range(shnum):
        name_off, typ, off, size = sh(i)
        end = strtab.find(b"\0", name_off)
        name = strtab[name_off:end].decode(errors="replace")
        if name.startswith(".text."):
            out[name[len(".text."):]] = size
    return out


def cuobjdump_sections(path: Path) -> dict[str, int]:
    tool = shutil.which("cuobjdump") or next((str(p) for p in Path("/usr/local").glob("cuda*/bin/cuobjdump")), None)
    if not tool:
        return {}
    try:
        txt = subprocess.run([tool, "-elf", str(path)], capture_output=True, text=True, timeout=120).stdout
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    # section header lines look like:  "  3  ...  .text._Z6kernelPf   PROGBITS ... size"
    for m in re.finditer(r"\.text\.(\S+)\s+PROGBITS\s+\S+\s+\S+\s+(0x[0-9a-fA-F]+|\d+)", txt):
        out[m.group(1)] = int(m.group(2), 0)
    return out


def scan(paths: list[Path]) -> list[dict]:
    rows = []
    for root in paths:
        files = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()]
        for f in files:
            if f.suffix == ".cubin":
                secs = elf_text_sections(f.read_bytes())
            elif f.suffix == ".so":
                secs = cuobjdump_sections(f)
            else:
                continue
            for k, size in secs.items():
                rows.append({"kernel": k, "bytes": size, "kb": round(size / 1024, 1), "file": str(f)})
    rows.sort(key=lambda r: -r["bytes"])
    return rows


def warm_dirs() -> list[Path]:
    import tempfile
    out = [Path(os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton/cache")),
           Path(os.environ.get("TORCH_EXTENSIONS_DIR", Path.home() / ".cache/torch_extensions"))]
    tmp = Path(tempfile.gettempdir())
    with __import__("contextlib").suppress(OSError):
        out += [d for d in tmp.iterdir() if d.is_dir() and any(d.glob("*.so")) and not d.name.startswith("okc_")]
    return out


def ncu_names(path: Path) -> set[str]:
    import csv as _csv
    rows = list(_csv.reader(path.read_text(errors="replace").splitlines()))
    h = next((i for i, r in enumerate(rows) if r and r[0] == "ID"), None)
    if h is None or "Kernel Name" not in rows[h]:
        return set()
    k = rows[h].index("Kernel Name")
    return {r[k] for r in rows[h + 1:] if len(r) > k and r[k]}


def name_match(kernel: str, names: set[str]) -> bool:
    return any(kernel == n or kernel in n or n.split("(")[0].split("<")[0].strip() in kernel for n in names if n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--min-kb", type=float, default=0)
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--names-from", default=None)
    args = ap.parse_args()
    paths = [Path(p) for p in args.paths] + (warm_dirs() if args.warm else [])
    paths = paths or [Path(os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton/cache"))]
    rows = [r for r in scan([p for p in paths if p.exists()]) if r["kb"] >= args.min_kb]
    if args.names_from:
        names = ncu_names(Path(args.names_from))
        rows = [r for r in rows if name_match(r["kernel"], names)]
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["kernel", "bytes", "kb", "file"])
            w.writeheader()
            w.writerows(rows)
    for r in rows[:40]:
        print(f"{r['kb']:8.1f} KB  {r['kernel'][:90]}")
    print(f"{len(rows)} kernels", file=sys.stderr)


if __name__ == "__main__":
    main()
