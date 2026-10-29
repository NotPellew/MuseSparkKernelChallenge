#!/usr/bin/env python3
"""k12probe preflight (this PC, no GPU): device-only compile of the probe's CUDA source with the judge nvcc 13.0.88
(dev/tools/nvcc13, global compile slot), ptxas -v per kernel (regs, spills, any wgmma serialization note), and SASS
counts per kernel: WARPGROUP.DEPBAR (gsb0 0x0 / 0x1), WARPGROUP.ARRIVE, HGMMA, BAR.
  python3 dev/k12probe/sass_check.py [hopper|smoke]      -> dev/k12probe/results/sass_<mode>.json
"""
import collections
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import k12probe  # noqa: E402

mode = sys.argv[1] if len(sys.argv) > 1 else "hopper"
hopper = mode != "smoke"
work = f"/tmp/k12_sass_{mode}"
os.makedirs(work, exist_ok=True)
cu = os.path.join(work, "k12.cu")
with open(cu, "w") as f:
    f.write(k12probe.cuda_source(hopper))
arch = "sm_90a" if hopper else "sm_120"
nvcc = os.path.join(ROOT, "dev/tools/nvcc13")
cubin = os.path.join(work, "k12.cubin")
sys.path.insert(0, os.path.join(ROOT, "dev/tools"))
import pathlib  # noqa: E402
import preflight  # noqa: E402  (the nvcc13_check header shim: 13.4 headers the 13.0 wheels lack, no glibc rsqrt)
shim = preflight.make_shim(pathlib.Path(work))
# the flags torch's load_inline adds to every .cu (COMMON_NVCC_FLAGS) + the probe's extra_cuda_cflags
cmd = [nvcc, "-cubin", f"-arch={arch}", "-O3", "-std=c++20", "-lineinfo", "--expt-relaxed-constexpr",
       "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__", "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
       "-D__CUDA_NO_HALF2_OPERATORS__", f"-I{shim}", "-Xptxas", "-v", "-o", cubin, cu]
p = subprocess.run(cmd, capture_output=True, text=True)
log = p.stdout + p.stderr
open(os.path.join(work, "ptxas.log"), "w").write(log)
if p.returncode:
    print(log[-4000:])
    sys.exit(f"COMPILE FAIL rc {p.returncode}")


def short(mangled):
    m = re.search(r"k12pILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E", mangled)
    if m:
        return "k12p a{} cn{} pf{} w{}".format(*m.groups())
    m = re.search(r"(m32[wv])_gemmILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb(\d)ELi(\d+)E(?:Li(-?\d+)E)?", mangled)
    if m:
        g = m.groups()
        return f"{g[0]} bn{g[1]} pf{g[4]} q{g[5]}" + (f" w{g[8]}" if g[8] is not None else " asis")
    return mangled[:60]


ptx = collections.defaultdict(dict)
cur = None
for line in log.splitlines():
    m = re.search(r"Compiling entry function '([^']+)'", line)
    if m:
        cur = m.group(1)
        continue
    if cur is None:
        continue
    m = re.search(r"Used (\d+) registers", line)
    if m:
        ptx[cur]["regs"] = int(m.group(1))
    m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
    if m:
        ptx[cur]["stack"], ptx[cur]["spill_st"], ptx[cur]["spill_ld"] = map(int, m.groups())
    if "wgmma" in line.lower() or "serializ" in line.lower():
        ptx[cur].setdefault("notes", []).append(line.strip())
# notes that name a function outside the "Compiling entry" block
for line in log.splitlines():
    if ("wgmma" in line.lower() or "serializ" in line.lower()) and "Compiling" not in line:
        m = re.search(r"'(_Z[^']+)'", line)
        if m:
            ptx[m.group(1)].setdefault("notes", [])
            if line.strip() not in ptx[m.group(1)]["notes"]:
                ptx[m.group(1)]["notes"].append(line.strip())

cuobjdump = "/usr/local/cuda-13.4/bin/cuobjdump"
sass = subprocess.run([cuobjdump, "-sass", cubin], capture_output=True, text=True).stdout
open(os.path.join(work, "k12.sass"), "w").write(sass)
counts = collections.defaultdict(collections.Counter)
cur = None
for line in sass.splitlines():
    m = re.match(r"\s*Function : (\S+)", line)
    if m:
        cur = m.group(1)
        continue
    if cur is None or "/*" not in line:
        continue
    c = counts[cur]
    if "WARPGROUP.DEPBAR" in line:
        mm = re.search(r"gsb0, (0x[0-9a-f]+)", line)
        c["depbar_" + (mm.group(1) if mm else "?")] += 1
    if "WARPGROUP.ARRIVE" in line:
        c["wg_arrive"] += 1
    if re.search(r"\bHGMMA\.", line):
        c["hgmma"] += 1
    if re.search(r"\bBAR\.", line):
        c["bar"] += 1
    if re.search(r"\bLDG\.", line):
        c["ldg"] += 1
    if re.search(r"\bUTMALDG\b|\bUBLKCP\b|UTMA", line):
        c["tma"] += 1
    if re.search(r"\b(PRMT)\b", line):
        c["prmt"] += 1
    if re.search(r"\b(STL|LDL)\b", line):
        c["local"] += 1
    c["instr"] += 1
rows = {}
for fn in sorted(set(ptx) | set(counts), key=short):
    if not re.search(r"k12p|m32[wv]_gemm", fn):
        continue
    r = dict(ptx.get(fn, {}))
    r.update(counts.get(fn, {}))
    rows[short(fn)] = r
    notes = r.get("notes", [])
    print(f"{short(fn):30s} regs {r.get('regs', '?'):>3} spill {r.get('spill_st', '?')}/{r.get('spill_ld', '?')} "
          f"stack {r.get('stack', '?')}  hgmma {r.get('hgmma', 0):2d} depbar0 {r.get('depbar_0x0', 0)} depbar1 {r.get('depbar_0x1', 0)} "
          f"arrive {r.get('wg_arrive', 0)} ldg {r.get('ldg', 0)} tma {r.get('tma', 0)} prmt {r.get('prmt', 0)} local {r.get('local', 0)} "
          f"instr {r.get('instr', 0)}" + (f"\n    NOTES: {notes}" if notes else ""))
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
out = os.path.join(HERE, "results", f"sass_{mode}.json")
json.dump({"cmd": " ".join(cmd), "kernels": rows}, open(out, "w"), indent=1)
print(f"SASS_CHECK_OK {out}")
