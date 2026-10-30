#!/usr/bin/env python3
"""Writes the four preflight-only variant files from r3z_c1b.py (TINY2 / MID define tuples get the arm's flags appended,
exactly what r3z_run.py's arm_defs does at bs 8 / 16). Compare each against r3z_c1b.py with dev/tools/preflight.py."""
import hashlib
import os
HERE = os.path.dirname(os.path.abspath(__file__))
t = open(os.path.join(HERE, "r3z_c1b.py"), encoding="utf-8").read()
V = {"r3z_v1z.py": ("V1z", '("-DOKC_SKSM=1",)'),
     "r3z_pad1.py": ("V1zp", '("-DOKC_SKSM=1", "-DOKC_SKPAD=1")'),
     "r3z_pad2.py": ("V1zq", '("-DOKC_SKSM=1", "-DOKC_SKPAD=180224")'),
     "r3z_carve.py": ("V1zc", '("-DOKC_SKSM=1", "-DOKC_SKCARVE=100")')}
for name, (tag, extra) in V.items():
    a = "\nDIAG = False"
    assert t.count(a) == 1
    code = (f"\n# round3z variant {tag} (gen_variants.py): preflight only\n"
            f"TINY2_DEFINES, MID_DEFINES = tuple(TINY2_DEFINES) + {extra}, tuple(MID_DEFINES) + {extra}")
    s = t.replace(a, code + a)
    open(os.path.join(HERE, name), "w", encoding="utf-8").write(s)
    print("wrote", name, hashlib.md5(s.encode()).hexdigest())
