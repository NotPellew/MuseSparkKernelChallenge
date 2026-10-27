import os
import pathlib
import re
import subprocess

OUT = pathlib.Path("/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/r19fc_audit")
CUO = "/usr/local/cuda-13.4/bin/cuobjdump"
MODULES = {
    "mkw": "/tmp/moe_mkw_3d7a23a2fbac/moe_mkw_3d7a23a2fbac.so",
    "board": "/tmp/moe_w4a16_d543598aca1c/moe_w4a16_d543598aca1c.so",
}
for tag, so in MODULES.items():
    sass = subprocess.run([CUO, "-sass", so], check=True, capture_output=True, text=True).stdout
    (OUT / f"{tag}_all.sass").write_text(sass)
    resources = subprocess.run([CUO, "-res-usage", so], check=True, capture_output=True, text=True).stdout
    (OUT / f"{tag}_resources.txt").write_text(resources)
    funcs = re.split(r"\n\s*Function : ", sass)[1:]
    found = []
    for f in funcs:
        name = f.split("\n", 1)[0].strip()
        if tag == "mkw" and "mkw_gemmILi2ELi1ELi128ELi8E" in name:
            gated = "ELb1E" in name
            dest = OUT / ("mkw_k1.sass" if gated else "mkw_k2.sass")
            dest.write_text("Function : " + f)
            found.append((name, len(f.splitlines())))
    print(tag, "instructions", sum(len(f.splitlines()) for f in funcs), "selected", found, flush=True)
