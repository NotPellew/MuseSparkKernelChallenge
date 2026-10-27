"""REG / STACK / LDL / STL per kernel of a built .so (sm_90 SASS)."""
import sys, subprocess, re, collections
so = sys.argv[1]
cuobj = "/usr/local/cuda-13.4/bin/cuobjdump"
ru = subprocess.run([cuobj, "-res-usage", so], capture_output=True, text=True).stdout
res = {}
cur = None
for line in ru.splitlines():
    m = re.search(r"Function (\S+):", line)
    if m: cur = m.group(1); continue
    m = re.search(r"REG:(\d+) STACK:(\d+)", line)
    if m and cur: res[cur] = (int(m.group(1)), int(m.group(2)))
sass = subprocess.run([cuobj, "-sass", so], capture_output=True, text=True).stdout
cnt = collections.defaultdict(lambda: [0, 0, 0])
cur = None
for line in sass.splitlines():
    m = re.search(r"Function : (\S+)", line)
    if m: cur = m.group(1); continue
    if cur is None: continue
    if "LDL" in line: cnt[cur][0] += 1
    if "STL" in line: cnt[cur][1] += 1
    if re.search(r"/\*[0-9a-f]{4,}\*/", line): cnt[cur][2] += 1
dem = subprocess.run(["c++filt"], input="\n".join(res), capture_output=True, text=True).stdout.splitlines()
for (k, (r, s)), d in zip(res.items(), dem):
    if "moe_gemm" not in d: continue
    m = re.search(r"moe_gemm<(.*?)>", d)
    print(f"{m.group(1) if m else d[:80]:60s} REG {r:3d} STACK {s:3d} LDL {cnt[k][0]:3d} STL {cnt[k][1]:3d} instr {cnt[k][2]}")
