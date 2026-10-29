#!/usr/bin/env python3
"""SASS sanity of the probe's sm_90a builds (run in the judge image: fp_jobs.sh sass). Per build: counts of the weight-feed
instructions (UBLKCP = cp.async.bulk, UTMALDG = tensor TMA), the math (HGMMA / HMMA), LDG / LDS / STG; and the identity
check: fp_c1b.py's default builds (no probe macro) must have the same SASS as c1b's own cached builds."""
import glob
import hashlib
import os
import re
import subprocess
import sys

FP, C1B = sys.argv[1], sys.argv[2]
OPS = ("UBLKCP", "UTMALDG", "HGMMA", "HMMA", "LDG", "LDS", "STG", "SYNCS", "ATOMG", "RED")
CUOBJ = next(p for p in ("/usr/local/cuda/bin/cuobjdump", "cuobjdump") if os.path.exists(p) or p == "cuobjdump")


def sass(so):
    t = subprocess.run([CUOBJ, "-sass", so], capture_output=True, text=True).stdout
    return "\n".join(l for l in t.splitlines() if not l.lstrip().startswith(("Fatbin", "code for", "arch =", "host =",
                                                                              "compile_size", "identifier")) and l.strip())


def counts(t):
    c = {}
    for op in OPS:
        c[op] = len(re.findall(r"\b" + op + r"(\.[A-Z0-9_.]+)?\b", t))
    return c


def builds(root, pat):
    out = {}
    for d in sorted(glob.glob(os.path.join(root, pat))):
        so = glob.glob(os.path.join(d, "*.so"))
        if so:
            out[os.path.basename(d)] = so[0]
    return out


fp = builds(FP, "okc_*fp29*")
c1 = builds(C1B, "okc_moe_w4a16_c1b_*sm90a")
print("| build | " + " | ".join(OPS) + " | sass md5 |")
print("|---" * (len(OPS) + 2) + "|")
md = {}
for name, so in list(c1.items()) + list(fp.items()):
    t = sass(so)
    md[name] = hashlib.md5(t.encode()).hexdigest()[:10]
    c = counts(t)
    print(f"| {name} | " + " | ".join(str(c[o]) for o in OPS) + f" | {md[name]} |", flush=True)
print("\nidentity (fp_c1b default build vs c1b cached build, same defines):")
for name in fp:
    if "fpnomath" in name or "fpt1" in name or "stream" in name or "_long" in name:   # _long = hashed probe-macro build
        continue
    twin = name.replace("okc_moe_w4a16_fp29_", "okc_moe_w4a16_c1b_")
    print(f"  {name}: " + ("SAME SASS" if md.get(twin) == md[name] else f"DIFFERENT vs {twin} ({md.get(twin)})"))
