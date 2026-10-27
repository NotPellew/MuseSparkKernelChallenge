"""Build one full CUDA source (load_inline, board flags, sm_90) and print/store the per-kernel SASS line counts + register usage.
usage: python build_and_dump.py SRC.cu WORKDIR [--include DIR]"""
import os, subprocess, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sass_compare as sc
src, work = sys.argv[1], sys.argv[2]
inc = sys.argv[4:5] if len(sys.argv) > 3 and sys.argv[3] == "--include" else []
os.makedirs(work, exist_ok=True)
cfl = "-O3 -std=c++20 -gencode=arch=compute_90,code=sm_90 --expt-relaxed-constexpr -lineinfo".split()
so = sc.build("one", open(src).read(), cfl, work, inc)
print(so)
funcs = sc.dump_sass(so)
dm = sc.demangle(list(funcs))
usage = subprocess.run([sc.CUOBJDUMP, "-res-usage", so], capture_output=True, text=True).stdout
for k in funcs:
    m = re.search(re.escape(k) + r":\s*\n\s*(REG:\d+ STACK:\d+ SHARED:\d+ LOCAL:\d+)", usage)
    print(f"{len(funcs[k]):6d} lines  {m.group(1) if m else '?':36s} {dm[k]}")
