"""Freeze with freeze_r14.py on the r15 source (moe_cuda_src_r15.py + driver_r14.py), then drop the lab-only
MOE_LAB streaming kernel blocks (never compiled in a frozen file: MOE_LAB is 0) so the file holds only what it runs.
usage: python r15/freeze_r15.py <table log> <out.py> [freeze_r14 options]"""
import re
import subprocess
import sys

args = sys.argv[1:]
out = args[1]
subprocess.run([sys.executable, "freeze_r14.py"] + args + ["--src", "moe_cuda_src_r15.py", "--noknobs", "--strip"], check=True)
s = open(out).read()
n0 = s.count("MOE_LAB")
s = s.replace("#ifndef MOE_LAB\n#define MOE_LAB 0     // lab only: contiguous streaming reference kernel\n#endif\n", "")
s, n = re.subn(r"#if MOE_LAB\n.*?#endif\n", "", s, flags=re.S)
assert "MOE_LAB" not in s and "lab_stream" not in s, "lab code left"
open(out, "w").write(s)
print(f"stripped {n} MOE_LAB blocks ({n0} mentions) from {out}")
