#!/usr/bin/env python3
import glob
import os
import re
import subprocess

paths = sorted(glob.glob("/okc_cache/torch_ext/**/okc_moe_w4a16_v216h5_*/*.so", recursive=True))
paths += sorted(glob.glob("/okc_cache/torch_ext/**/okc_moe_w4a16_constroute1_*/*.so", recursive=True))
for path in paths:
    name = os.path.basename(os.path.dirname(path))
    text = subprocess.run(["cuobjdump", "--dump-sass", path], text=True, stdout=subprocess.PIPE, check=True).stdout
    current = None
    maximum = 0
    sizes = {}
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Function : "):
            if current is not None:
                sizes[current] = maximum + 16
            current = stripped[len("Function : "):]
            maximum = -16
        match = re.search(r"/\*([0-9a-fA-F]+)\*/", line)
        if current is not None and match:
            maximum = max(maximum, int(match.group(1), 16))
    if current is not None:
        sizes[current] = maximum + 16
    for function, size in sizes.items():
        if "moe_fused" in function:
            print(f"SASS_SIZE module={name} function={function} bytes={size}", flush=True)
print("SASS_SIZE_DONE", flush=True)
